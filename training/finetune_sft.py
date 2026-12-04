#!/usr/bin/env python3
"""Supervised fine-tuning for a saved MathMentorGPT checkpoint.

This is a single-process full-parameter fine-tuner intended for small model profiles
(e.g. the ~30M T4 experiment). It deliberately refuses large models by default.
It does not initialize random weights: a real pretraining checkpoint is required.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

try:
    from .model import MathMentorGPT, ModelConfig
except ImportError:  # Running as: python training/finetune_sft.py
    from model import MathMentorGPT, ModelConfig


def read_jsonl(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: malformed JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: record must be a JSON object")
            yield line_number, row


def validate_messages(row: dict[str, Any], path: Path, line_number: int):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"{path}:{line_number}: messages must contain at least two turns")
    cleaned = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{path}:{line_number}: message {index} must be an object")
        role = message.get("role")
        text = message.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"{path}:{line_number}: unsupported role at message {index}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}:{line_number}: empty/non-text message at index {index}")
        if role == "system" and index != 0:
            raise ValueError(f"{path}:{line_number}: system message must be first")
        cleaned.append({"role": role, "content": text.strip()})
    dialogue = [item["role"] for item in cleaned if item["role"] != "system"]
    if not dialogue or dialogue[0] != "user" or dialogue[-1] != "assistant":
        raise ValueError(f"{path}:{line_number}: dialogue must start with user and end with assistant")
    if any(role != ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(dialogue)):
        raise ValueError(f"{path}:{line_number}: user and assistant turns must alternate")
    return cleaned


class ConversationDataset(Dataset):
    """Tokenize on load and mask all prompt tokens from the SFT loss."""

    def __init__(self, path: Path, tokenizer: Tokenizer, max_length: int):
        self.examples: list[tuple[list[int], list[bool]]] = []
        self.stats = {"records_read": 0, "invalid_records": 0, "truncated_records": 0}
        bos_id = tokenizer.token_to_id("<bos>")
        eos_id = tokenizer.token_to_id("<eos>")
        if eos_id is None:
            raise ValueError("Tokenizer must contain the <eos> token")
        for line_number, row in read_jsonl(path):
            self.stats["records_read"] += 1
            try:
                messages = validate_messages(row, path, line_number)
            except ValueError:
                self.stats["invalid_records"] += 1
                continue

            token_ids: list[int] = [bos_id] if bos_id is not None else []
            target_mask: list[bool] = [False] if bos_id is not None else []
            for message in messages:
                header_ids = tokenizer.encode(f"\n### {message['role'].upper()}\n").ids
                body_ids = tokenizer.encode(message["content"]).ids
                token_ids.extend(header_ids)
                target_mask.extend([False] * len(header_ids))
                token_ids.extend(body_ids)
                is_assistant = message["role"] == "assistant"
                target_mask.extend([is_assistant] * len(body_ids))
                token_ids.append(eos_id)
                target_mask.append(is_assistant)

            # Inputs are tokens[:-1], targets are tokens[1:]. Retain the newest
            # context when a conversation exceeds the selected context length.
            if len(token_ids) > max_length + 1:
                token_ids = token_ids[-(max_length + 1):]
                target_mask = target_mask[-(max_length + 1):]
                self.stats["truncated_records"] += 1
            supervised_tokens = sum(target_mask[1:])
            if len(token_ids) < 3 or supervised_tokens == 0:
                self.stats["invalid_records"] += 1
                continue
            self.examples.append((token_ids, target_mask))

        if not self.examples:
            raise ValueError(f"{path}: no usable conversations with assistant targets were found")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def make_collate_fn(pad_id: int):
    def collate(batch):
        max_input = max(len(item[0]) - 1 for item in batch)
        inputs = torch.full((len(batch), max_input), pad_id, dtype=torch.long)
        targets = torch.full((len(batch), max_input), -100, dtype=torch.long)
        for row_index, (ids, mask) in enumerate(batch):
            input_ids = ids[:-1]
            target_ids = ids[1:]
            target_mask = mask[1:]
            length = len(input_ids)
            inputs[row_index, :length] = torch.tensor(input_ids, dtype=torch.long)
            target_tensor = torch.tensor(target_ids, dtype=torch.long)
            target_tensor[~torch.tensor(target_mask, dtype=torch.bool)] = -100
            targets[row_index, :length] = target_tensor
        return inputs, targets
    return collate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Pretrained MathMentorGPT .pt checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer JSON from the same pretraining run")
    parser.add_argument("--train", default="training/data/combined_sft/train.jsonl")
    parser.add_argument("--validation", default="training/data/combined_sft/validation.jsonl")
    parser.add_argument("--output-dir", default="training/sft-checkpoints")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--max-parameters", type=int, default=100_000_000,
                        help="Safety limit for full fine-tuning; use a supported multi-GPU method for larger models")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def learning_rate(step: int, total: int, warmup: int, peak: float) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        count = int((targets != -100).sum().item())
        if count == 0:
            continue
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")
        ):
            _, loss = model(inputs, targets)
        total_loss += float(loss.item()) * count
        total_tokens += count
    model.train()
    if total_tokens == 0:
        raise ValueError("Validation split contains no assistant target tokens")
    return total_loss / total_tokens


def save_checkpoint(model, config, tokenizer_path, output_dir, step, val_loss, args):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"mathmentor-sft-step-{step:07d}.pt"
    target = output_dir / filename
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({
        "model": state,
        "model_config": config.__dict__,
        "step": step,
        "stage": "supervised_finetuning",
        "validation_loss": val_loss,
        "base_checkpoint": str(Path(args.checkpoint).name),
        "training_args": vars(args),
    }, target)
    shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
    (output_dir / "LATEST").write_text(filename, encoding="utf-8")
    print(f"Saved SFT checkpoint: {target}", flush=True)


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("steps, batch-size, and grad-accum must all be positive")
    if args.learning_rate <= 0:
        raise SystemExit("learning-rate must be positive")

    checkpoint_path, tokenizer_path = Path(args.checkpoint), Path(args.tokenizer)
    train_path, validation_path = Path(args.train), Path(args.validation)
    for path in (checkpoint_path, tokenizer_path, train_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input does not exist: {path}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )

    print(f"Loading base checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError("Checkpoint must contain 'model' and 'model_config' entries")
    config = ModelConfig(**checkpoint["model_config"])
    model = MathMentorGPT(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    parameter_count = model.parameter_count()
    print(f"Model parameters: {parameter_count:,}", flush=True)
    if parameter_count > args.max_parameters:
        raise RuntimeError(
            f"Refusing full fine-tuning of {parameter_count:,} parameters; limit is "
            f"{args.max_parameters:,}. This script is for small single-device profiles. "
            "Use a separately implemented and tested LoRA/FSDP route for larger models."
        )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({vocab_size}) exceeds checkpoint vocabulary ({config.vocab_size})"
        )
    sequence_length = args.sequence_length or min(config.max_seq_len, 512)
    if sequence_length < 8 or sequence_length > config.max_seq_len:
        raise ValueError(f"sequence-length must be between 8 and {config.max_seq_len}")
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<eos>")
    if pad_id is None:
        raise ValueError("Tokenizer must contain <pad> or <eos>")

    print("Tokenizing assistant-only training targets...", flush=True)
    train_data = ConversationDataset(train_path, tokenizer, sequence_length)
    validation_data = ConversationDataset(validation_path, tokenizer, sequence_length)
    print("Train data:", json.dumps(train_data.stats), f"usable={len(train_data):,}", flush=True)
    print("Validation data:", json.dumps(validation_data.stats),
          f"usable={len(validation_data):,}", flush=True)

    collate = make_collate_fn(pad_id)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    model = model.to(device)
    model.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and not use_bf16))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=0.01, eps=1e-8,
    )
    iterator = iter(train_loader)
    best_loss = float("inf")
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    for step in range(args.steps):
        lr = learning_rate(step, args.steps, args.warmup_steps, args.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for _ in range(args.grad_accum):
            try:
                inputs, targets = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                inputs, targets = next(iterator)
            inputs = inputs.to(device)
            targets = targets.to(device)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")
            ):
                _, loss = model(inputs, targets)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % 10 == 0 or step == 0:
            print(
                f"step {step + 1}/{args.steps} | train loss {running_loss:.4f} "
                f"| lr {lr:.3e} | elapsed {time.time() - started:.0f}s",
                flush=True,
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            val_loss = evaluate(model, validation_loader, device, amp_dtype)
            record = {"step": step + 1, "train_loss": running_loss, "validation_loss": val_loss}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"validation assistant-token loss: {val_loss:.4f}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(model, config, tokenizer_path, output_dir, step + 1, val_loss, args)
        elif (step + 1) % args.save_every == 0:
            save_checkpoint(model, config, tokenizer_path, output_dir, step + 1, None, args)

    print(f"Fine-tuning finished. Best validation loss: {best_loss:.4f}", flush=True)
    print("Evaluate the saved checkpoint on a separate held-out test set before deployment.")


if __name__ == "__main__":
    main()
