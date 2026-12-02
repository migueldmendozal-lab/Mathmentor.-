# MathMentor Titan 40B

This folder defines the **40B-scale architecture configuration and its allocation-free parameter estimator**. It is not a trained model and does not contain 40B weights.

## Architecture

The configuration reuses the decoder-only Transformer implementation in `training/model.py`:

| Component | Setting |
|---|---:|
| Architecture | Dense decoder-only Transformer |
| Parameters | 39,954,607,424 (~39.95B) |
| Layers | 20 |
| Hidden width | 11,072 |
| Attention heads | 32 |
| Head dimension | 346 |
| MLP | SwiGLU, 4× expansion |
| Vocabulary | 65,536 |
| Context | 4,096 tokens |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Embeddings | Tied |

The head dimension is even, as required by the shared RoPE implementation. Parameter count is calculated analytically using the same bias-free attention, SwiGLU, embedding and RMSNorm components as the shared model code.

## Inspect the estimate

```bash
python training-40b/estimate.py
```

Expected result: **39,954,607,424 parameters**. Weight-only storage is approximately 159.8 GB FP32, 79.9 GB BF16, 40.0 GB INT8 or 20.0 GB INT4 (decimal GB). This excludes quantization metadata, optimizer state, gradients, activations, communication buffers and runtime overhead.

## Validation

The lightweight tests validate the full configuration without allocating the 40B model. They also run a forward/backward pass on a tiny instance of the same shared Transformer implementation:

```bash
python training-40b/test_architecture.py
```

To build the matching 65,536-token tokenizer from a properly licensed corpus, the shared preparation script supports an explicit vocabulary size:

```bash
python training/prepare_data.py --input training/data/raw --output training-40b/data/processed --vocab-size 65536
```

Use only text you have permission to use. Record source, license and restrictions. A small smoke-test corpus is not enough to pretrain a 40B model.

## Important training limitation

**Do not launch full-scale 40B training with the current generic trainer.** The existing trainer currently constructs the complete model before wrapping it with FSDP. At 40B parameters, that initialization is not safe or practical; full-scale support needs meta-device/sharded initialization, validated distributed checkpointing, and measured memory and throughput planning. The trainer now explicitly refuses configurations above 10B parameters rather than attempting a likely out-of-memory run.

A real 40B training run would require a large multi-GPU cluster, a substantial high-quality licensed corpus, a distributed systems plan, and independent held-out evaluation. No paid compute has been provisioned.

## Honest status

- 40B architecture configuration: present
- Analytical parameter/storage estimator: present
- Allocation-safe architecture tests: present
- Full 40B training support: **not implemented**
- Trained weights/checkpoint: **not present**
- Training run or accuracy results: **not performed**
- Connected to the live MathMentor website: **no**

A parameter count is not a measure of intelligence. Do not describe this model as trained until a real training run completes and independent evaluations are reported.
