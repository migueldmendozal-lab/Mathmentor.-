#!/usr/bin/env python3
"""Qualitative smoke test for a saved MathMentor QLoRA adapter."""
import argparse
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--max-new-tokens", type=int, default=180)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this smoke test.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    qconfig = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype, quantization_config=qconfig, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    system = "You are MathMentor, a clear, patient, and natural general-purpose AI assistant. Be accurate and explain reasoning when useful."
    for index, prompt in enumerate(PROMPTS, 1):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(output[0][inputs.shape[-1]:], skip_special_tokens=True)
        print(f"\n--- TEST {index} ---\nUSER: {prompt}\nMATHMENTOR: {answer.strip()}")

if __name__ == "__main__":
    main()
