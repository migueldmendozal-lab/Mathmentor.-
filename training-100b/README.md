# MathMentor Titan 100B

This directory adds a roughly 100-billion-parameter architecture specification and an allocation-free estimator. It does **not** contain trained weights or a completed training system.

## Architecture

| Component | Setting |
|---|---:|
| Parameters | 101,809,267,200 (~101.81B) |
| Layers | 33 |
| Hidden width | 13,824 |
| Attention heads | 48 |
| Head dimension | 288 |
| MLP | SwiGLU, 4× expansion |
| Vocabulary | 65,536 |
| Context | 4,096 tokens |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Embeddings | Tied |

The parameter estimate follows the shared bias-free attention + SwiGLU decoder implementation. Run `python training-100b/estimate.py` to reproduce it.

## Weight-only storage estimate

- FP32: about 407.2 GB
- BF16: about 203.6 GB
- INT8: about 101.8 GB
- INT4: about 50.9 GB

These are decimal GB for weights only. They exclude optimizer state, gradients, activations, communication buffers, runtime overhead and quantization metadata. Training memory can be many times larger.

## Safe validation

Run `python training-100b/test_architecture.py`. The tests validate the configuration and analytic count without allocating the full model. The forward/backward test uses a tiny instance of the shared model only.

## Training status and limitations

- Architecture config and analytic estimator: included
- Tiny-model architecture test: included
- 100B model weights/checkpoint: **not present**
- Full-scale distributed trainer and sharded initialization: **not implemented**
- Full training or accuracy evaluation: **not performed**
- Live MathMentor integration: **not connected**

The existing generic trainer deliberately refuses models above 10B because it constructs the complete model before FSDP wrapping. Do not remove that guard or launch this configuration with that trainer. A real run needs a correctly implemented and independently tested sharded initialization/checkpoint pipeline, a suitable multi-node GPU cluster, licensed high-quality training data, and substantial engineering and compute resources. No paid compute is started by this change.

A parameter count does not establish intelligence or performance. This is an architecture specification, not a trained 100B AI.
