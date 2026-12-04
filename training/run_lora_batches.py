#!/usr/bin/env python3
"""Run every QLoRA dataset batch, carrying adapter weights forward between batches.

This orchestrates training/train_lora.py. It does not require GPU libraries for
--dry-run, so the batch plan can be inspected on a CPU-only machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable


TRAIN_SCRIPT = Path(__file__).resolve().with_name("train_lora.py")
SPLIT_NAMES = ("train", "validation", "test")


def count_split_records(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing split: {path}")
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: malformed JSON ({exc.msg})") from exc
            if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
                raise ValueError(f"{path}:{line_no}: expected an object with a messages array")
            messages = row["messages"]
            if len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: messages must have at least two turns")
            for index, message in enumerate(messages):
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                ):
                    raise ValueError(f"{path}:{line_no}: invalid message at index {index}")
            dialogue = [m["role"] for m in messages if m["role"] != "system"]
            if (
                not dialogue
                or dialogue[0] != "user"
                or dialogue[-1] != "assistant"
                or any(
                    role != ("user" if index % 2 == 0 else "assistant")
                    for index, role in enumerate(dialogue)
                )
            ):
                raise ValueError(f"{path}:{line_no}: dialogue roles must alternate user/assistant")
            count += 1
    if count == 0:
        raise ValueError(f"{path}: split is empty")
    return count


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_path(output_dir: Path, batch_index: int) -> Path:
    return output_dir / f"batch_{batch_index:03d}" / "final_adapter"


def adapter_is_complete(path: Path) -> bool:
    has_weights = (
        (path / "adapter_model.safetensors").is_file()
        or (path / "adapter_model.bin").is_file()
    )
    return (path / "adapter_config.json").is_file() and has_weights


def build_command(
    args: argparse.Namespace,
    batch_index: int,
    resume_adapter: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--data-dir", str(args.data_dir),
        "--model-id", args.model_id,
        "--output-dir", str(args.output_dir),
        "--batch-size", str(args.batch_size),
        "--batch-index", str(batch_index),
        "--num-train-epochs", str(args.num_train_epochs),
        "--max-length", str(args.max_length),
        "--learning-rate", str(args.learning_rate),
    ]
    if resume_adapter is not None:
        command.extend(["--resume-adapter", str(resume_adapter)])
    if args.no_4bit:
        command.append("--no-4bit")
    if args.kaggle_backup_dir is not None:
        command.extend(["--kaggle-backup-dir", str(args.kaggle_backup_dir)])
    return command


def write_progress(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_batches(
    args: argparse.Namespace,
    runner: Callable = subprocess.run,
) -> dict:
    split_paths = {name: args.data_dir / f"{name}.jsonl" for name in SPLIT_NAMES}
    train_count = count_split_records(split_paths["train"])
    for name in ("validation", "test"):
        count_split_records(split_paths[name])
    split_fingerprints = {
        name: fingerprint(path) for name, path in split_paths.items()
    }
    expected_setup = {
        "model_id": args.model_id,
        "batch_size": args.batch_size,
        "train_examples": train_count,
        "data_fingerprints": split_fingerprints,
        "num_train_epochs": args.num_train_epochs,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "no_4bit": args.no_4bit,
    }

    total_batches = math.ceil(train_count / args.batch_size)
    if args.start_batch >= total_batches:
        raise ValueError(
            f"start-batch {args.start_batch} is outside the {total_batches} available batches"
        )
    final_batch = total_batches
    if args.max_batches is not None:
        final_batch = min(total_batches, args.start_batch + args.max_batches)

    progress_path = args.output_dir / "training_progress.json"
    previous_progress = None
    if progress_path.is_file():
        try:
            previous_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid progress file {progress_path}: {exc.msg}") from exc
        status = previous_progress.get("status")
        active_states = {"running", "failed", "partial"}
        if status in active_states:
            mismatches = [
                key for key, value in expected_setup.items()
                if previous_progress.get(key) != value
            ]
            if mismatches:
                raise ValueError(
                    "Refusing to resume because the dataset or training setup changed: "
                    + ", ".join(mismatches)
                )
            if previous_progress.get("next_batch") != args.start_batch:
                raise ValueError(
                    f"Progress file expects next_batch={previous_progress.get('next_batch')}, "
                    f"but --start-batch={args.start_batch} was supplied."
                )
        elif status == "completed":
            raise ValueError(
                "This output directory already contains a completed run. "
                "Choose a new --output-dir to train a fresh adapter."
            )
        elif args.start_batch > 0:
            raise ValueError(
                "Cannot resume from this progress state. Start with batch 0 or use a matching "
                "running/failed/partial progress file."
            )

    completed: list[int] = []
    previous_adapter: Path | None = None
    if args.start_batch > 0:
        previous_adapter = adapter_path(args.output_dir, args.start_batch - 1)
        if not args.dry_run and not adapter_is_complete(previous_adapter):
            raise FileNotFoundError(
                "Cannot resume: previous batch adapter is missing or incomplete: "
                + str(previous_adapter)
            )

    payload = {
        "status": "planned" if args.dry_run else "running",
        **expected_setup,
        "total_batches": total_batches,
        "start_batch": args.start_batch,
        "stop_before_batch": final_batch,
        "completed_batches_this_run": completed,
        "next_batch": args.start_batch,
        "note": "A completed batch means train_lora.py returned successfully and saved adapter config plus weights.",
    }

    for batch_index in range(args.start_batch, final_batch):
        current_adapter = adapter_path(args.output_dir, batch_index)
        current_batch_dir = current_adapter.parent
        if not args.dry_run and current_batch_dir.exists():
            can_recover = (
                previous_progress is not None
                and previous_progress.get("status") in {"running", "failed"}
                and previous_progress.get("current_batch") == batch_index
                and previous_progress.get("next_batch") == batch_index
            )
            if adapter_is_complete(current_adapter) and can_recover:
                print(
                    f"Recovering batch {batch_index + 1}: adapter files were saved before "
                    "the previous session stopped.",
                    flush=True,
                )
                completed.append(batch_index)
                previous_adapter = current_adapter
                payload["completed_batches_this_run"] = completed
                payload["last_completed_batch"] = batch_index
                payload["next_batch"] = batch_index + 1
                write_progress(progress_path, payload)
                previous_progress = payload
                continue
            if not adapter_is_complete(current_adapter) and can_recover:
                print(
                    f"Removing incomplete output for batch {batch_index + 1}; "
                    "it will be retrained from the previous completed adapter.",
                    flush=True,
                )
                shutil.rmtree(current_batch_dir)
            else:
                raise FileExistsError(
                    "Refusing to overwrite existing output for batch "
                    f"{batch_index}: {current_batch_dir}. Inspect it before retrying."
                )

        command = build_command(args, batch_index, previous_adapter)
        print(
            f"\n=== QLoRA batch {batch_index + 1}/{total_batches} "
            f"(examples {(batch_index * args.batch_size) + 1}-"
            f"{min((batch_index + 1) * args.batch_size, train_count)} of {train_count}) ===",
            flush=True,
        )
        print("COMMAND:", " ".join(command), flush=True)

        if args.dry_run:
            previous_adapter = current_adapter
            continue

        payload["current_batch"] = batch_index
        payload["next_batch"] = batch_index
        write_progress(progress_path, payload)
        try:
            runner(command, check=True)
        except subprocess.CalledProcessError:
            payload["status"] = "failed"
            payload["failed_batch"] = batch_index
            payload["next_batch"] = batch_index
            write_progress(progress_path, payload)
            raise

        if not adapter_is_complete(current_adapter):
            payload["status"] = "failed"
            payload["failed_batch"] = batch_index
            payload["error"] = (
                "Training process exited successfully but adapter config or weights "
                "were not saved."
            )
            write_progress(progress_path, payload)
            raise RuntimeError(payload["error"])

        completed.append(batch_index)
        previous_adapter = current_adapter
        payload["completed_batches_this_run"] = completed
        payload["last_completed_batch"] = batch_index
        payload["next_batch"] = batch_index + 1
        write_progress(progress_path, payload)
        previous_progress = payload

    if args.dry_run:
        payload["status"] = "dry_run"
        payload["final_adapter_expected"] = str(adapter_path(args.output_dir, final_batch - 1))
        print("\nDry run only: no model was downloaded and no training was started.")
        return payload

    payload["status"] = "completed" if final_batch == total_batches else "partial"
    if previous_adapter is not None:
        payload["final_adapter"] = str(previous_adapter)
    write_progress(progress_path, payload)
    print("\nTraining orchestration status:", payload["status"])
    print("Progress record:", progress_path)
    if previous_adapter is not None:
        print("Latest adapter:", previous_adapter)
    if payload["status"] == "partial":
        print("Next batch index:", final_batch)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--start-batch", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Optional limit for a planned partial run; resume with --start-batch.")
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--kaggle-backup-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print every batch command without importing GPU libraries or training.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.start_batch < 0:
        parser.error("--batch-size must be positive and --start-batch must be non-negative")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if args.num_train_epochs <= 0 or args.max_length < 2 or args.learning_rate <= 0:
        parser.error("epochs, max-length, and learning-rate must be positive")
    return args


def main() -> int:
    args = parse_args()
    try:
        run_batches(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"QLoRA batch runner stopped safely: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
