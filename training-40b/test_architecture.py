"""Small, allocation-safe tests for the 40B configuration and shared architecture."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from model import MathMentorGPT, ModelConfig  # noqa: E402
from estimate import estimate  # noqa: E402


class Titan40BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((Path(__file__).with_name("config.json")).read_text())

    def test_config_is_compatible_with_shared_transformer(self):
        model_cfg = ModelConfig(**self.config["model"])
        self.assertEqual(model_cfg.head_dim, 346)
        self.assertEqual(model_cfg.head_dim % 2, 0)
        self.assertEqual(model_cfg.max_seq_len, 4096)

    def test_parameter_and_storage_estimate(self):
        result = estimate(self.config)
        self.assertEqual(result["parameters"], 39_954_607_424)
        self.assertAlmostEqual(result["billions"], 39.954607424)
        self.assertAlmostEqual(result["weight_storage_decimal_GB"]["BF16"], 79.909214848)

    def test_shared_model_forward_backward_on_tiny_config(self):
        tiny = ModelConfig(
            vocab_size=128,
            d_model=64,
            n_layers=2,
            n_heads=4,
            mlp_ratio=4,
            max_seq_len=32,
        )
        model = MathMentorGPT(tiny)
        import torch

        tokens = torch.randint(0, tiny.vocab_size, (1, 8))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (1, 8, tiny.vocab_size))
        self.assertIsNotNone(loss)
        loss.backward()


if __name__ == "__main__":
    unittest.main(verbosity=2)
