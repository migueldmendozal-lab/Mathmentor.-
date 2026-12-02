"""Allocation-safe validation; never constructs the full 100B model."""
from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from model import MathMentorGPT, ModelConfig  # noqa: E402
from estimate import estimate  # noqa: E402


class Titan100BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((Path(__file__).with_name("config.json")).read_text())

    def test_config_is_compatible_with_shared_transformer(self):
        cfg = ModelConfig(**self.config["model"])
        self.assertEqual(cfg.head_dim, 288)
        self.assertEqual(cfg.head_dim % 2, 0)
        self.assertEqual(cfg.max_seq_len, 4096)

    def test_parameter_and_storage_estimate(self):
        result = estimate(self.config)
        self.assertEqual(result["parameters"], 101_809_267_200)
        self.assertAlmostEqual(result["billions"], 101.8092672)
        self.assertAlmostEqual(result["weight_storage_decimal_GB"]["BF16"], 203.6185344)

    def test_shared_model_forward_backward_on_tiny_config(self):
        import torch
        tiny = ModelConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4,
                           mlp_ratio=4, max_seq_len=32)
        model = MathMentorGPT(tiny)
        tokens = torch.randint(0, tiny.vocab_size, (1, 8))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (1, 8, tiny.vocab_size))
        self.assertIsNotNone(loss)
        loss.backward()


if __name__ == "__main__":
    unittest.main(verbosity=2)
