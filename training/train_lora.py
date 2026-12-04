#!/usr/bin/env python3
"""Train MathMentor QLoRA in deterministic sequential batches.

Uses Transformers Trainer directly for compatibility with older TRL versions.
Only assistant response tokens contribute to the training loss.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments


def encode_conversation(messages, tokenizer, max_length):
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Each record must contain at least a user and assistant message.")
    if messages[-1].get("role") != "assistant":
        raise ValueError("Each training conversation must end with an assistant message.")

    # Qwen3's default generation prompt may open an implicit <think> block.
    # Disable thinking consistently so the assistant prefix in the prompt exactly
    # matches the start of the completed assistant message in the full sequence.
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True,
        enable_thinking=False,
    )
    full_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        enable_thinking=False,
    )
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    if isinstance(full_ids, dict):
        full_ids = full_ids["input_ids"]

    prefix_len = len(prompt_ids)
    if full_ids[:prefix_len] != prompt_ids:
        raise ValueError("Chat template did not produce a matching assistant prefix.")

    input_ids = full_ids[:max_length]
    labels = list(input_ids)
    labels[:min(prefix_len, len(labels))] = [-100] * min(prefix_len, len(labels))
    if not input_ids or all(token == -100 for token in labels):
        raise ValueError("No assistant target tokens remain; increase --max-length.")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class ConversationCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        width = max(len(row["input_ids"]) for row in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in features:
            padding = width - len(row["input_ids"])
            batch["input_ids"].append(row["input_ids"] + [self.pad_token_id] * padding)
            batch["attention_mask"].append(row["attention_mask"] + [0] * padding)
            batch["labels"].append(row["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mathmentor-qwen3-0.6b-lora"))
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--batch-index", type=int, default=0, help="Zero-based batch number.")
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--kaggle-backup-dir", type=Path, default=None,
                        help="If set, upload each completed adapter batch to this private Kaggle Dataset folder.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected; no training was started.")
    if args.batch_size < 1 or args.batch_index < 0:
        raise SystemExit("batch-size must be positive and batch-index must be zero or greater.")
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        if not (args.data_dir / name).is_file():
            raise SystemExit(f"Missing {args.data_dir / name}; run prepare_all_sft.py first.")
    if args.resume_adapter and not (args.resume_adapter / "adapter_config.json").is_file():
        raise SystemExit(f"No adapter_config.json found in {args.resume_adapter}")

    raw = load_dataset("json", data_files={
        "train": str(args.data_dir / "train.jsonl"),
        "validation": str(args.data_dir / "validation.jsonl"),
    })
    for split in raw:
        extras = [name for name in raw[split].column_names if name != "messages"]
        if extras:
            raw[split] = raw[split].remove_columns(extras)

    all_train = raw["train"].shuffle(seed=42)
    start = args.batch_index * args.batch_size
    if start >= len(all_train):
        raise SystemExit(f"Batch {args.batch_index} starts beyond {len(all_train)} training examples.")
    end = min(start + args.batch_size, len(all_train))
    selected = all_train.select(range(start, end))
    count = math.ceil(len(all_train) / args.batch_size)
    print(f"Batch {args.batch_index + 1}/{count}: records {start + 1}-{end} of {len(all_train)}.")

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    quant_config = None
    if not args.no_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            raise SystemExit("bitsandbytes is required for QLoRA; fix it or use --no-4bit.") from exc
        quant_config = BitsAndBytesConfig(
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
        quantization_config=quant_config,
        device_map="auto",
    )
    model.config.use_cache = False
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model)

    if args.resume_adapter:
        model = PeftModel.from_pretrained(model, str(args.resume_adapter), is_trainable=True)
        print(f"Resuming adapter weights from {args.resume_adapter}")
    else:
        model = get_peft_model(model, LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
        print("Starting the first batch with a new LoRA adapter.")

    def tokenize_row(row):
        return encode_conversation(row["messages"], tokenizer, args.max_length)

    train_data = selected.map(tokenize_row, remove_columns=selected.column_names)
    eval_data = raw["validation"].map(
        tokenize_row, remove_columns=raw["validation"].column_names
    )

    output = args.output_dir / f"batch_{args.batch_index:03d}"
    output.mkdir(parents=True, exist_ok=True)
    grad_accum = 16
    steps = math.ceil(len(train_data) / grad_accum)
    warmup = max(1, round(steps * args.num_train_epochs * 0.03))
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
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
        report_to="none",
        seed=42,
        data_seed=42,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=ConversationCollator(tokenizer.pad_token_id),
        tokenizer=tokenizer,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    final_dir = output / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if args.kaggle_backup_dir is not None:
        backup_script = Path(__file__).with_name("backup_kaggle_adapter.py")
        backup_command = [
            sys.executable, str(backup_script),
            "--adapter-dir", str(final_dir),
            "--batch-index", str(args.batch_index),
            "--backup-dir", str(args.kaggle_backup_dir),
        ]
        backup_result = subprocess.run(backup_command, text=True)
        if backup_result.returncode != 0:
            raise SystemExit(
                "The batch finished and its local adapter was saved, but the Kaggle backup failed. "
                "Do not start the next batch until the backup succeeds."
            )

    trainer.log_metrics("train", train_result.metrics)
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", eval_metrics)

    print(f"Saved batch {args.batch_index + 1} adapter to: {final_dir}")
    if args.batch_index + 1 < count:
        print(f"Next batch: --batch-index {args.batch_index + 1} --resume-adapter {final_dir}")
    else:
        print("All training examples have been covered.")
    print("Adapter weights continue between batches; optimizer state restarts each batch.")
    print("This adapter is not yet integrated into the browser runtime or deployed.")


if __name__ == "__main__":
    main()
