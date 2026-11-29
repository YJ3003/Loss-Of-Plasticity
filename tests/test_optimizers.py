"""Unit tests for Milestone 4: GradientDescentOptimizer."""

import unittest

import numpy as np

from src.backpropagation import Gradients
from src.network import TransparentMLP
from src.optimizers import GradientDescentOptimizer


class TestGradientDescentOptimizer(unittest.TestCase):
    """Verify parameter update rules, learning-rate validation, and error handling."""

    def test_updates_all_four_parameters_accurately(self) -> None:
        network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)
        before = network.get_parameters()

        grads = Gradients(
            dW1=np.full((2, 3), 0.2),
            db1=np.full((1, 3), -0.5),
            dW2=np.full((3, 1), 0.1),
            db2=np.full((1, 1), 0.4),
            dZ2=np.zeros((1, 1)),
            dA1=np.zeros((1, 3)),
            dZ1=np.zeros((1, 3)),
        )

        lr = 0.25
        optimizer = GradientDescentOptimizer(learning_rate=lr)
        optimizer.step(network, grads)

        np.testing.assert_allclose(network.W1, before["W1"] - lr * grads.dW1)
        np.testing.assert_allclose(network.b1, before["b1"] - lr * grads.db1)
        np.testing.assert_allclose(network.W2, before["W2"] - lr * grads.dW2)
        np.testing.assert_allclose(network.b2, before["b2"] - lr * grads.db2)

    def test_invalid_learning_rates_rejected(self) -> None:
        for bad_lr in (0.0, -0.01, -5.0, np.nan, np.inf, -np.inf, True, False):
            with self.assertRaises(ValueError):
                GradientDescentOptimizer(learning_rate=bad_lr)

    def test_bad_gradients_rejected_atomically(self) -> None:
        network = TransparentMLP(seed=42)
        before = network.get_parameters()
        optimizer = GradientDescentOptimizer(learning_rate=0.1)

        # Wrong dW2 shape should fail before mutating W1 or b1.
        wrong_shape_grads = Gradients(
            dW1=np.ones((2, 3)),
            db1=np.ones((1, 3)),
            dW2=np.ones((2, 1)),
            db2=np.ones((1, 1)),
            dZ2=np.zeros((1, 1)),
            dA1=np.zeros((1, 3)),
            dZ1=np.zeros((1, 3)),
        )
        with self.assertRaises(ValueError):
            optimizer.step(network, wrong_shape_grads)

        # Non-finite gradient should fail atomically too.
        nan_grads = Gradients(
            dW1=np.ones((2, 3)),
            db1=np.ones((1, 3)),
            dW2=np.array([[1.0], [np.nan], [0.0]]),
            db2=np.ones((1, 1)),
            dZ2=np.zeros((1, 1)),
            dA1=np.zeros((1, 3)),
            dZ1=np.zeros((1, 3)),
        )
        with self.assertRaises(ValueError):
            optimizer.step(network, nan_grads)

        after = network.get_parameters()
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(before[name], after[name])


if __name__ == "__main__":
    unittest.main()
