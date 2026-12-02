# MathMentor Titan 40B

This directory is a **design and validation scaffold**, not a trained model.

## Architecture
- Dense decoder-only Transformer
- 20 layers, width 11,072, 32 attention heads (head dimension 346)
- 65,536-token vocabulary, tied token embeddings
- RoPE, RMSNorm, causal self-attention, SwiGLU MLP
- 4,096-token context in the initial design

The parameter estimator is analytical and allocates no model weights. Run:

```bash
python training-40b/estimate.py
```

The count is an estimate under the documented matrix and normalization assumptions. Biases, tokenizer tables, optimizer states, gradients, activations, communication buffers, and checkpoint metadata can change real memory requirements.

## Storage estimate
Weight-only storage is approximately 160 GB FP32, 80 GB BF16, 40 GB INT8, or 20 GB INT4 (decimal units), based on a 40-billion-parameter target. Quantization metadata and runtime memory are additional.

## Safe development sequence
1. Validate the architecture with a tiny configuration on a normal development machine.
2. Build and test a deduplicated, licensed, high-quality mathematics/science dataset.
3. Establish held-out evaluation sets for arithmetic, algebra, geometry, calculus, proofs, physics, and general language.
4. Run small-scale training experiments and verify that loss decreases and evaluation improves.
5. Only consider full-scale distributed training after a hardware, storage, networking, data-governance, and budget review.

Do not run full-scale training from this repository by default. The 40B configuration cannot be loaded or trained on a typical laptop, phone, or browser. Full training needs a large multi-GPU cluster and substantially more memory than the weights alone. Do not provision paid compute without explicit approval from the account holder and a parent/guardian.

## Honest status
- Architecture specification: present
- Parameter estimator: present
- Trained 40B weights: **not present**
- Training run / benchmark results: **not performed**
- Connected to the MathMentor website: **no**

A parameter count is not a measure of intelligence. The model becomes useful only after legitimate training, evaluation, and safety testing.
