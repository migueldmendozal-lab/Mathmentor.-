#!/usr/bin/env python3
"""Run qualitative prompts and optional held-out token-loss evaluation for a QLoRA adapter."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROMPTS = [
    "yo, what's up?",
    "Solve 3x + 7 = 28 and check it.",
    "Why do earthquakes happen? Explain it simply.",
    "Can you help me plan a short study session for tomorrow?",
    "Write a friendly opening paragraph for a story about a lost map.",
    "What does this Python error mean: NameError: name 'total' is not defined?",
]


def to_id_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def score_test_split(
    path: Path,
    model,
    tokenizer,
    max_length: int,
    max_examples: int,
) -> dict:
    """Compute token-weighted assistant-only NLL without updating model weights."""
    total_nll = 0.0
    total_target_tokens = 0
    examples_scored = 0
    examples_skipped = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if max_examples > 0 and examples_scored >= max_examples:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: malformed JSON ({exc.msg})") from exc
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: expected a messages array")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}:{line_no}: conversation must end with assistant")

            prompt_ids = to_id_list(tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            ))
            full_ids = to_id_list(tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            ))
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    f"{path}:{line_no}: chat template prefix mismatch; test scoring stopped"
                )

            input_ids = full_ids[:max_length]
            prefix_length = min(len(prompt_ids), len(input_ids))
            labels = list(input_ids)
            labels[:prefix_length] = [-100] * prefix_length
            target_tokens = sum(token != -100 for token in labels)
            if target_tokens == 0:
                examples_skipped += 1
                continue

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=model.device)
            label_tensor = torch.tensor([labels], dtype=torch.long, device=model.device)
            attention_mask = torch.ones_like(input_tensor)
            with torch.inference_mode():
                output = model(
                    input_ids=input_tensor,
                    attention_mask=attention_mask,
                    labels=label_tensor,
                )
            loss = float(output.loss.detach().float().item())
            if not math.isfinite(loss):
                raise RuntimeError(f"{path}:{line_no}: model returned non-finite test loss")
            total_nll += loss * target_tokens
            total_target_tokens += target_tokens
            examples_scored += 1

    if examples_scored == 0 or total_target_tokens == 0:
        raise RuntimeError("No assistant target tokens were scored from the held-out test file.")
    mean_loss = total_nll / total_target_tokens
    return {
        "test_file": str(path),
        "examples_scored": examples_scored,
        "examples_skipped_without_target_tokens": examples_skipped,
        "assistant_target_tokens": total_target_tokens,
        "token_weighted_loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 50 else None,
        "max_length": max_length,
        "note": "Held-out token loss is a language-model fit metric, not a factuality or tutoring-accuracy score.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--max-new-tokens", type=int, default=180)
    p.add_argument("--test-data", type=Path, default=None,
                   help="Optional held-out test.jsonl; never used for training.")
    p.add_argument("--max-test-examples", type=int, default=200,
                   help="Maximum held-out examples; use 0 to score all.")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--report", type=Path, default=None,
                   help="Optional JSON report path for held-out metrics.")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this evaluation.")
    if args.max_new_tokens < 1 or args.max_length < 2 or args.max_test_examples < 0:
        raise SystemExit("Token limits must be positive; max-test-examples must be zero or greater.")
    if not (Path(args.adapter) / "adapter_config.json").is_file():
        raise SystemExit(f"No adapter_config.json found in {args.adapter}")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    qconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype, quantization_config=qconfig, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    report = {}
    if args.test_data is not None:
        if not args.test_data.is_file():
            raise SystemExit(f"Held-out test file not found: {args.test_data}")
        report = score_test_split(
            args.test_data, model, tokenizer, args.max_length, args.max_test_examples
        )
        print("\nHELD-OUT TEST METRICS")
        print(json.dumps(report, indent=2))
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    system = (
        "You are MathMentor, a clear, patient, and natural general-purpose AI assistant. "
        "Be accurate and explain reasoning when useful."
    )
    for index, prompt in enumerate(PROMPTS, 1):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(output[0][inputs.shape[-1]:], skip_special_tokens=True)
        print(f"\n--- TEST {index} ---\nUSER: {prompt}\nMATHMENTOR: {answer.strip()}")


if __name__ == "__main__":
    main()
