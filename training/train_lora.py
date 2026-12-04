#!/usr/bin/env python3
"""QLoRA SFT runner for the merged MathMentor chat dataset."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mathmentor-qwen3-0.6b-lora"))
    p.add_argument("--num-train-epochs", type=float, default=2.0)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--no-4bit", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. Run this script in a GPU runtime; no training was started.")
    for filename in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        if not (args.data_dir / filename).is_file():
            raise SystemExit(f"Missing {args.data_dir / filename}; run prepare_all_sft.py first.")

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    quantization_config = None
    if not args.no_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            raise SystemExit("bitsandbytes is required for QLoRA. Reinstall training/requirements-lora.txt or pass --no-4bit.") from exc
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
        args.model_id, torch_dtype=compute_dtype,
        quantization_config=quantization_config, device_map="auto",
    )
    model.config.use_cache = False

    dataset = load_dataset("json", data_files={
        "train": str(args.data_dir / "train.jsonl"),
        "validation": str(args.data_dir / "validation.jsonl"),
    })
    for split in dataset:
        extra_columns = [col for col in dataset[split].column_names if col != "messages"]
        if extra_columns:
            dataset[split] = dataset[split].remove_columns(extra_columns)

    per_device_train_batch_size = 1
    gradient_accumulation_steps = 16
    steps_per_epoch = math.ceil(
        len(dataset["train"]) / (per_device_train_batch_size * gradient_accumulation_steps)
    )
    total_training_steps = math.ceil(steps_per_epoch * args.num_train_epochs)
    warmup_steps = max(1, round(total_training_steps * 0.03))
    print(
        f"Training examples: {len(dataset['train'])} | "
        f"Estimated optimizer steps: {total_training_steps} | "
        f"Warmup steps: {warmup_steps}"
    )

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        max_length=args.max_length,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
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
        model=model, args=training_args,
        train_dataset=dataset["train"], eval_dataset=dataset["validation"],
        processing_class=tokenizer, peft_config=lora_config,
    )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    metrics = trainer.evaluate()
    final_dir = args.output_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    trainer.log_metrics("train", result.metrics)
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", metrics)
    print(f"Adapter saved to: {final_dir}")
    print("This adapter has not been exported to the browser runtime or deployed.")

if __name__ == "__main__":
    main()
