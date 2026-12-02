#!/usr/bin/env python3
"""Analytical parameter and weight-storage estimator; never allocates model weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def estimate(config: dict[str, Any]) -> dict[str, Any]:
    """Estimate this repository's bias-free attention + SwiGLU decoder architecture."""
    model = config.get("model", config)
    vocab = int(model["vocab_size"])
    width = int(model["d_model"])
    layers = int(model["n_layers"])
    heads = int(model["n_heads"])
    ratio = int(model["mlp_ratio"])
    tied = bool(model.get("tie_embeddings", True))

    if width % heads:
        raise ValueError("d_model must be divisible by n_heads")
    head_dim = width // heads
    if head_dim % 2:
        raise ValueError("RoPE implementation requires an even attention head dimension")
    if min(vocab, width, layers, heads, ratio) <= 0:
        raise ValueError("Model dimensions must all be positive")

    # Four bias-free attention matrices (Q, K, V, output).
    attention_per_layer = 4 * width * width
    # Three bias-free SwiGLU matrices (gate, up, down), with hidden=ratio*width.
    mlp_per_layer = 3 * ratio * width * width
    embeddings = vocab * width
    if not tied:
        embeddings *= 2
    # Two RMSNorm scales per block plus one final RMSNorm.
    norms = (2 * layers + 1) * width
    total = layers * (attention_per_layer + mlp_per_layer) + embeddings + norms

    return {
        "parameters": total,
        "billions": total / 1_000_000_000,
        "head_dim": head_dim,
        "weight_storage_decimal_GB": {
            "FP32": total * 4 / 1_000_000_000,
            "BF16": total * 2 / 1_000_000_000,
            "INT8": total / 1_000_000_000,
            "INT4": total * 0.5 / 1_000_000_000,
        },
        "scope": "weights only; excludes optimizer, gradients, activations, buffers, and quantization metadata",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(json.dumps({"config": config, "estimate": estimate(config)}, indent=2))


if __name__ == "__main__":
    main()
