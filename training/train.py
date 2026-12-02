"""Train the MathMentor 1B language model with PyTorch FSDP.

Launch a real multi-GPU run with:
  torchrun --standalone --nproc_per_node=8 training/train.py \
    --data-dir training/data/processed --config training/config.json

This is a from-scratch pretraining loop. It does not download weights or data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from functools import partial

from model import MathMentorGPT, ModelConfig, TransformerBlock


def parse_args():
    parser = argparse.ArgumentParser(description="Train MathMentorGPT-1B from scratch")
    parser.add_argument("--config", default="training/config.json")
    parser.add_argument("--data-dir", default="training/data/processed")
    parser.add_argument("--checkpoint-dir", default="training/checkpoints")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--allow-single-process", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a tiny randomly initialized model to check the pipeline; not a 1B training run.")
    return parser.parse_args()


def load_config(path: str, smoke_test: bool):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = ModelConfig(**raw["model"])
    train_cfg = raw["training"]
    if smoke_test:
        cfg = ModelConfig(
            vocab_size=32768, d_model=128, n_layers=2, n_heads=4,
            mlp_ratio=4, max_seq_len=128, dropout=0.0,
        )
        train_cfg = {**train_cfg, "micro_batch_size": 1,
                     "gradient_accumulation_steps": 1, "sequence_length": 64,
                     "max_steps": 2, "eval_every": 1, "save_every": 2}
    return cfg, train_cfg


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed 1B training requires CUDA GPUs on this setup.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world_size, device


def get_batch(memory_map, batch_size, seq_len, device, rng):
    if len(memory_map) <= seq_len + 1:
        raise ValueError(
            f"Dataset has {len(memory_map):,} tokens, but sequence_length={seq_len} needs more."
        )
    starts = rng.integers(0, len(memory_map) - seq_len - 1, size=batch_size)
    x = np.stack([memory_map[i:i + seq_len] for i in starts]).astype(np.int64, copy=False)
    y = np.stack([memory_map[i + 1:i + seq_len + 1] for i in starts]).astype(np.int64, copy=False)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def lr_for_step(step, max_steps, warmup, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model, val_data, device, batch_size, seq_len, batches, rng, world_size):
    model.eval()
    local_loss = torch.zeros(2, device=device, dtype=torch.float64)
    for _ in range(batches):
        x, y = get_batch(val_data, batch_size, seq_len, device, rng)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            _, loss = model(x, y)
        local_loss[0] += loss.detach().double()
        local_loss[1] += 1
    if world_size > 1:
        dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
    mean_loss = (local_loss[0] / local_loss[1].clamp_min(1)).item()
    model.train()
    return mean_loss


def save_checkpoint(model, optimizer, step, val_loss, config, output_dir, rank, tokenizer_path):
    output_dir = Path(output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, FSDP):
        full_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_config):
            state = model.state_dict()
    else:
        state = model.state_dict()
    if rank == 0:
        target = output_dir / f"mathmentor-1b-step-{step:09d}.pt"
        torch.save({
            "model": state,
            "model_config": config.__dict__,
            "step": step,
            "validation_loss": val_loss,
            "parameter_count": (
                4 + 3 * config.mlp_ratio
            ) * config.n_layers * config.d_model * config.d_model
            + (2 * config.n_layers + 1) * config.d_model
            + config.vocab_size * config.d_model
            + (0 if config.tie_embeddings else config.vocab_size * config.d_model),
        }, target)
        if tokenizer_path and Path(tokenizer_path).exists():
            import shutil
            shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
        (output_dir / "LATEST").write_text(target.name, encoding="utf-8")
        print(f"Saved checkpoint: {target}", flush=True)


def main():
    args = parse_args()
    # Read and size-check the model before initializing CUDA/NCCL or allocating weights.
    config, train_cfg = load_config(args.config, args.smoke_test)
    estimated_parameters = (
        (4 + 3 * config.mlp_ratio) * config.n_layers * config.d_model * config.d_model
        + (2 * config.n_layers + 1) * config.d_model
        + config.vocab_size * config.d_model
        + (0 if config.tie_embeddings else config.vocab_size * config.d_model)
    )
    if estimated_parameters > 10_000_000_000 and not args.smoke_test:
        raise RuntimeError(
            f"Refusing to instantiate {estimated_parameters:,} parameters with this trainer. "
            "It currently builds the full FP32 model before FSDP wrapping, so it is not safe "
            "for 10B+ models. A meta-device/sharded initialization and distributed-checkpoint "
            "implementation is required first. No model weights have been allocated."
        )

    rank, local_rank, world_size, device = init_distributed()
    if world_size == 1 and not args.allow_single_process and not args.smoke_test:
        raise RuntimeError(
            "A 1B model is not practical on a single ordinary device. Launch with "
            "torchrun across multiple GPUs and FSDP, or use --smoke-test for a tiny pipeline check."
        )

    if world_size > 1 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This FSDP configuration requires CUDA GPUs with BF16 support.")

    torch.manual_seed(42)  # identical initial model shards on every FSDP rank
    random.seed(42 + rank)
    np_rng = np.random.default_rng(42 + rank)
    if args.steps is not None:
        train_cfg["max_steps"] = args.steps
    if args.eval_every is not None:
        train_cfg["eval_every"] = args.eval_every
    if args.save_every is not None:
        train_cfg["save_every"] = args.save_every
    if args.micro_batch_size is not None:
        train_cfg["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum is not None:
        train_cfg["gradient_accumulation_steps"] = args.grad_accum
    if args.sequence_length is not None:
        train_cfg["sequence_length"] = args.sequence_length
    seq_len = int(train_cfg["sequence_length"])
    if seq_len > config.max_seq_len:
        raise ValueError("sequence_length cannot exceed model max_seq_len")

    data_dir = Path(args.data_dir)
    train_path, val_path = data_dir / "train.bin", data_dir / "val.bin"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path} or {val_path}. Run training/prepare_data.py first."
        )
    summary_path = data_dir / "dataset_summary.json"
    if summary_path.exists():
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tokenizer_vocab = int(dataset_summary.get("vocab_size", 0))
        if tokenizer_vocab > config.vocab_size:
            raise ValueError(
                f"Tokenizer has {tokenizer_vocab:,} tokens but model supports "
                f"{config.vocab_size:,}. Rebuild the tokenizer with the configured vocabulary."
            )
        if tokenizer_vocab != config.vocab_size and not args.smoke_test:
            raise ValueError(
                f"Full pretraining requires a populated {config.vocab_size:,}-token vocabulary; "
                f"the current tokenizer has {tokenizer_vocab:,}. Use a larger corpus and retrain it."
            )
    elif not args.smoke_test:
        raise FileNotFoundError("dataset_summary.json is missing; run prepare_data.py first.")

    train_data = np.memmap(train_path, dtype=np.uint32, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint32, mode="r")
    if rank == 0:
        print(f"Train tokens: {len(train_data):,}; validation tokens: {len(val_data):,}")
        print(f"Architecture: {config.n_layers} layers, width {config.d_model}, "
              f"{config.n_heads} heads, context {config.max_seq_len}")

    model = MathMentorGPT(config)
    # Use rank-specific stochastic streams after the identical initialization.
    torch.manual_seed(42 + rank)
    param_count = model.parameter_count()
    if rank == 0:
        print(f"Trainable parameters: {param_count:,} ({param_count / 1e9:.4f}B)")
    model.config.activation_checkpointing = True

    if world_size > 1 and not args.smoke_test:
        policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={TransformerBlock})
        precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
        model = FSDP(
            model,
            auto_wrap_policy=policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=precision,
            device_id=torch.cuda.current_device(),
            use_orig_params=True,
            limit_all_gathers=True,
        )
    else:
        model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(train_cfg["weight_decay"]),
        eps=1e-8,
    )
    steps = int(train_cfg["max_steps"])
    accum = int(train_cfg["gradient_accumulation_steps"])
    batch_size = int(train_cfg["micro_batch_size"])
    warmup = int(train_cfg["warmup_steps"])
    eval_every = int(train_cfg["eval_every"])
    save_every = int(train_cfg["save_every"])
    max_lr = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_learning_rate"])
    checkpoint_dir = args.checkpoint_dir
    tokenizer_path = str(data_dir / "tokenizer.json")
    best_val = float("inf")
    start = time.time()

    for step in range(steps):
        model.train()
        current_lr = lr_for_step(step, steps, warmup, max_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for micro_step in range(accum):
            x, y = get_batch(train_data, batch_size, seq_len, device, np_rng)
            sync_context = (
                model.no_sync()
                if isinstance(model, FSDP) and micro_step < accum - 1
                else torch.enable_grad()
            )
            with sync_context:
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16,
                    enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
                ):
                    _, loss = model(x, y)
                    loss = loss / accum
                loss.backward()
            running_loss += loss.detach().float().item()

        if isinstance(model, FSDP):
            model.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and (step % 10 == 0 or step == steps - 1):
            elapsed = time.time() - start
            print(f"step {step + 1}/{steps} | train loss {running_loss:.4f} | "
                  f"lr {current_lr:.3e} | elapsed {elapsed:.0f}s", flush=True)

        if (step + 1) % eval_every == 0 or step == steps - 1:
            val_loss = evaluate(
                model, val_data, device, batch_size, seq_len,
                batches=10 if not args.smoke_test else 2,
                rng=np_rng, world_size=world_size,
            )
            if rank == 0:
                print(f"validation loss: {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(model, optimizer, step + 1, val_loss, config,
                                checkpoint_dir, rank, tokenizer_path)

        elif (step + 1) % save_every == 0:
            save_checkpoint(model, optimizer, step + 1, None, config,
                            checkpoint_dir, rank, tokenizer_path)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
