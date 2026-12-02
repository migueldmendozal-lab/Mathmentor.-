#!/usr/bin/env python3
"""Analytical parameter and storage estimator; allocates no model weights."""
import argparse, json
from pathlib import Path

def estimate(c):
    v, d, L, r = (int(c[k]) for k in ("vocab_size","d_model","n_layers","mlp_ratio"))
    # Dense attention: Q,K,V,O = 4*d^2. SwiGLU: gate, up, down = 3*r*d^2.
    # This config uses mlp_ratio=4 and the standard 3-matrix SwiGLU block.
    per_layer = 4*d*d + 3*r*d*d
    embeddings = v*d if c.get("tie_embeddings", True) else 2*v*d
    norms = (2*L + 1)*d
    total = L*per_layer + embeddings + norms
    return {
        "parameters": total,
        "billions": total/1e9,
        "storage_decimal_GB": {
            "FP32": total*4/1e9,
            "BF16": total*2/1e9,
            "INT8": total/1e9,
            "INT4": total*0.5/1e9
        }
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    a=p.parse_args()
    c=json.loads(Path(a.config).read_text())
    print(json.dumps({"config":c,"estimate":estimate(c)}, indent=2))
if __name__=="__main__": main()
