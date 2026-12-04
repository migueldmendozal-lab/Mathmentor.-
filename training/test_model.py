"""Lightweight architecture tests; these use a small config, never instantiate the 1B model."""
import unittest

import torch

from model import MathMentorGPT, ModelConfig, expected_default_parameter_count


class MathMentorModelTests(unittest.TestCase):
    def test_parameter_formula_matches_module(self):
        config = ModelConfig(
            vocab_size=128, d_model=64, n_layers=2, n_heads=4,
            mlp_ratio=4, max_seq_len=32,
        )
        model = MathMentorGPT(config)
        expected = (
            16 * config.n_layers * config.d_model * config.d_model
            + (2 * config.n_layers + 1) * config.d_model
            + config.vocab_size * config.d_model
        )
        self.assertEqual(model.parameter_count(), expected)

    def test_default_architecture_is_about_one_billion_parameters(self):
        self.assertEqual(expected_default_parameter_count(), 1_006_696_320)

    def test_forward_backward_and_generation(self):
        config = ModelConfig(
            vocab_size=128, d_model=64, n_layers=2, n_heads=4,
            mlp_ratio=4, max_seq_len=32,
        )
        model = MathMentorGPT(config)
        tokens = torch.randint(0, config.vocab_size, (2, 12))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 12, config.vocab_size))
        self.assertIsNotNone(loss)
        loss.backward()
        generated = model.generate(tokens[:1, :2], max_new_tokens=3, temperature=0)
        self.assertEqual(tuple(generated.shape), (1, 5))


if __name__ == "__main__":
    unittest.main()
