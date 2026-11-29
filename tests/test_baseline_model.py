"""Unit tests for Milestone 7: PyTorch BaselineMLP architecture."""

import unittest

import torch

from research.models.mlp import BaselineMLP, MLPConfig


class TestBaselineMLP(unittest.TestCase):
    """Verify output shapes, configurable width, parameter counts, and raw logits."""

    def test_default_architecture_shapes_and_parameter_count(self) -> None:
        model = BaselineMLP()
        self.assertEqual(model.input_dim, 784)
        self.assertEqual(model.hidden_dim, 256)
        self.assertEqual(model.output_dim, 10)
        # (784*256 + 256) + (256*10 + 10) = 200,960 + 2,570 = 203,530
        self.assertEqual(model.count_parameters(), 203530)

        images = torch.randn(5, 1, 28, 28)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (5, 10))
        self.assertEqual(logits.dtype, torch.float32)

        # Already-flattened 2D batches are also supported.
        flat_logits = model(torch.randn(5, 784))
        self.assertEqual(tuple(flat_logits.shape), (5, 10))

    def test_returns_raw_logits_not_probabilities(self) -> None:
        torch.manual_seed(0)
        model = BaselineMLP()
        logits = model(torch.randn(8, 1, 28, 28) * 5.0)
        row_sums = logits.sum(dim=1)
        # Raw logits do not sum to 1 like softmax probabilities.
        self.assertFalse(torch.allclose(row_sums, torch.ones_like(row_sums)))

    def test_configurable_hidden_size(self) -> None:
        model = BaselineMLP(input_dim=32, hidden_dim=64, output_dim=4)
        self.assertEqual(model.get_config(), {"input_dim": 32, "hidden_dim": 64, "output_dim": 4})
        self.assertEqual(model.count_parameters(), (32 * 64 + 64) + (64 * 4 + 4))
        out = model(torch.randn(3, 32))
        self.assertEqual(tuple(out.shape), (3, 4))

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            MLPConfig(hidden_dim=0)
        with self.assertRaises(ValueError):
            BaselineMLP(input_dim=-1)
        with self.assertRaises(ValueError):
            BaselineMLP(hidden_dim=True)

        model = BaselineMLP()
        with self.assertRaises(ValueError):
            model(torch.randn(784))  # Missing batch dimension
        with self.assertRaises(ValueError):
            model(torch.randn(2, 1, 14, 14))  # Wrong flattened width


if __name__ == "__main__":
    unittest.main()
