"""Train a ByteLevel BPE tokenizer and turn licensed UTF-8 text into token streams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def source_files(root: Path) -> list[Path]:
    files = sorted(path for path in root.rglob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt corpus files found under {root}")
    return files


def iter_lines(files: list[Path]) -> Iterator[tuple[int, str]]:
    index = 0
    for path in files:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    yield index, line.rstrip("\n")
                    index += 1


def make_tokenizer(files: list[Path], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    # Keep the first non-empty row in training. Rows at indices 100, 200, ...
    # are reserved for validation to keep a deterministic holdout.
    tokenizer.train_from_iterator(
        (line for index, line in iter_lines(files) if index == 0 or index % 100 != 0),
        trainer=trainer,
    )
    return tokenizer


def encode_split(tokenizer: Tokenizer, files: list[Path], output: Path) -> tuple[int, int]:
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise RuntimeError("Tokenizer is missing the <eos> token")
    train_count = 0
    val_count = 0
    first_line = None
    with (output / "train.bin").open("wb") as train_file, (output / "val.bin").open("wb") as val_file:
        for index, line in iter_lines(files):
            if first_line is None:
                first_line = line
            encoded = tokenizer.encode(line).ids
            token_ids = np.asarray(encoded + [eos_id], dtype="<u4")
            is_validation = index > 0 and index % 100 == 0
            if is_validation:
                token_ids.tofile(val_file)
                val_count += len(token_ids)
            else:
                token_ids.tofile(train_file)
                train_count += len(token_ids)
        # Very small smoke-test corpora may not contain a held-out row.
        # Copying one short example gives the pipeline a non-empty validation stream;
        # it is not a meaningful quality evaluation.
        if val_count == 0 and first_line is not None:
            token_ids = np.asarray(tokenizer.encode(first_line).ids + [eos_id], dtype="<u4")
            token_ids.tofile(val_file)
            val_count += len(token_ids)
    return train_count, val_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="training/data/raw")
    parser.add_argument("--output", default="training/data/processed")
    parser.add_argument("--vocab-size", type=int, default=32768)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = source_files(input_dir)

    corpus_bytes = sum(path.stat().st_size for path in files)
    print(f"Found {len(files)} text files ({corpus_bytes:,} bytes).")
    print("Training tokenizer from the training split...")
    tokenizer = make_tokenizer(files, args.vocab_size)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    train_tokens, val_tokens = encode_split(tokenizer, files, output_dir)
    if train_tokens <= 2049 or val_tokens <= 2049:
        raise RuntimeError(
            "Corpus is too small for the default 2,048-token context. Add more licensed text "
            "or run a tiny custom-config smoke test."
        )
    summary = {
        "source_files": [str(path) for path in files],
        "vocab_size": tokenizer.get_vocab_size(),
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "tokenizer": str(tokenizer_path),
        "split": "deterministic 99/1 line holdout; tiny corpora duplicate one example for smoke testing",
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if train_tokens < 100_000_000:
        print(
            "WARNING: this is a pipeline-sized corpus, not enough to properly pretrain a 1B "
            "language model. High-quality pretraining generally needs billions of tokens."
        )


if __name__ == "__main__":
    main()
