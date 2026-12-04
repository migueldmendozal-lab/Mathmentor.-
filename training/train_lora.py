#!/usr/bin/env python3
"""Train MathMentor QLoRA in deterministic, sequential batches."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mathmentor-qwen3-0.6b-lora"))
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--batch-index", type=int, default=0, help="Zero-based batch number.")
    p.add_argument("--resume-adapter", type=Path, default=None, help="Previous batch's final_adapter directory.")
    p.add_argument("--num-train-epochs", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--no-4bit", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected; no training was started.")
    if args.batch_size < 1 or args.batch_index < 0:
        raise SystemExit("batch-size must be positive and batch-index must be zero or greater.")
    for filename in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        if not (args.data_dir / filename).is_file():
            raise SystemExit(f"Missing {args.data_dir / filename}; run prepare_all_sft.py first.")
    if args.resume_adapter is not None and not (args.resume_adapter / "adapter_config.json").is_file():
        raise SystemExit(f"No adapter_config.json found in {args.resume_adapter}")

    dataset = load_dataset("json", data_files={
        "train": str(args.data_dir / "train.jsonl"),
        "validation": str(args.data_dir / "validation.jsonl"),
    })
    for split in dataset:
        extra_columns = [col for col in dataset[split].column_names if col != "messages"]
        if extra_columns:
            dataset[split] = dataset[split].remove_columns(extra_columns)

    # Stable shuffle means each batch index always selects the same non-overlapping slice.
    train_all = dataset["train"].shuffle(seed=42)
    start = args.batch_index * args.batch_size
    if start >= len(train_all):
        raise SystemExit(
            f"Batch {args.batch_index} starts at {start}, beyond the {len(train_all)} training examples."
        )
    end = min(start + args.batch_size, len(train_all))
    train_batch = train_all.select(range(start, end))
    batch_count = math.ceil(len(train_all) / args.batch_size)
    print(
        f"Batch {args.batch_index + 1}/{batch_count}: examples {start + 1}-{end} "
        f"of {len(train_all)} (this batch has {len(train_batch)} examples)."
    )

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    quantization_config = None
    if not args.no_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            raise SystemExit("bitsandbytes is required for QLoRA; fix its installation or use --no-4bit.") from exc
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if args.resume_adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.resume_adapter), is_trainable=True)
        peft_config = None
        print(f"Continuing adapter weights from: {args.resume_adapter}")
    else:
        peft_config = lora_config
        print("Starting Batch 1 from the base model with a new LoRA adapter.")

    batch_output = args.output_dir / f"batch_{args.batch_index:03d}"
    batch_output.mkdir(parents=True, exist_ok=True)
    per_device_train_batch_size = 1
    gradient_accumulation_steps = 16
    optimizer_steps = math.ceil(
        len(train_batch) / (per_device_train_batch_size * gradient_accumulation_steps)
    ) * args.num_train_epochs
    warmup_steps = max(1, round(optimizer_steps * 0.03))
    print(f"Estimated optimizer steps: {math.ceil(optimizer_steps)}; warmup steps: {warmup_steps}")

    training_args = SFTConfig(
        output_dir=str(batch_output),
        num_train_epochs=args.num_train_epochs,
        max_length=args.max_length,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        assistant_only_loss=True,
        packing=False,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_batch,
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    result = trainer.train()
    metrics = trainer.evaluate()
    final_dir = batch_output / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    trainer.log_metrics("train", result.metrics)
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", metrics)
    print(f"Batch {args.batch_index + 1} adapter saved to: {final_dir}")
    if args.batch_index + 1 < batch_count:
        next_path = args.output_dir / f"batch_{args.batch_index + 1:03d}" / "final_adapter"
        print("For the next batch, use --resume-adapter", str(final_dir),
              "and --batch-index", args.batch_index + 1)
    else:
        print("All training examples have been covered.")
    print("Adapter weights continue between batches; optimizer state restarts for each batch.")
    print("The adapter is not yet integrated into the browser runtime or deployed.")


if __name__ == "__main__":
    main()
