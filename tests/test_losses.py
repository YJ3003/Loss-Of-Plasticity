"""Unit tests for Milestone 2: MSE and Binary Cross-Entropy losses."""

import math
import unittest
import warnings

import numpy as np

from src.losses import binary_cross_entropy, mean_squared_error
from src.network import TransparentMLP


class TestLossFunctions(unittest.TestCase):
    """Verify correctness, numerical stability, averaging, and input validation."""

    def test_mse_manual_calculation(self) -> None:
        y_true = np.array([[1.0], [0.0], [1.0]])
        y_pred = np.array([[0.8], [0.3], [0.5]])
        # ((1 - 0.8)^2 + (0 - 0.3)^2 + (1 - 0.5)^2) / 3 = (0.04 + 0.09 + 0.25) / 3
        expected = (0.04 + 0.09 + 0.25) / 3.0
        actual = mean_squared_error(y_true, y_pred)
        self.assertIsInstance(actual, float)
        self.assertAlmostEqual(actual, expected, places=12)

        # Perfect predictions yield zero MSE.
        self.assertAlmostEqual(mean_squared_error([0.0, 1.0], [0.0, 1.0]), 0.0, places=12)

    def test_bce_manual_calculation(self) -> None:
        y_true = np.array([[1.0], [0.0]])
        y_pred = np.array([[0.8], [0.25]])
        expected = -(math.log(0.8) + math.log(0.75)) / 2.0
        actual = binary_cross_entropy(y_true, y_pred)
        self.assertIsInstance(actual, float)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_bce_near_zero_and_one_stability(self) -> None:
        eps = 1e-12
        y_true = np.array([[1.0], [0.0], [1.0], [0.0]])
        y_pred = np.array([[0.0], [1.0], [1.0], [1e-16]])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss = binary_cross_entropy(y_true, y_pred, eps=eps)

        self.assertEqual(len(caught), 0)
        self.assertTrue(math.isfinite(loss))

        # Verify exact clipped formula:
        # sample 0 (y=1, p=0 -> eps): -log(eps)
        # sample 1 (y=0, p=1 -> 1-eps): -log(eps)
        # sample 2 (y=1, p=1 -> 1-eps): -log(1 - eps)
        # sample 3 (y=0, p=1e-16 -> eps): -log(1 - eps)
        expected = (-2.0 * math.log(eps) - 2.0 * math.log(1.0 - eps)) / 4.0
        self.assertAlmostEqual(loss, expected, places=12)

    def test_multi_sample_averaging(self) -> None:
        y_true = np.array([[1.0], [0.0], [1.0], [0.0]])
        y_pred = np.array([[0.9], [0.4], [0.2], [0.1]])

        individual_mses = [
            mean_squared_error(y_true[i : i + 1], y_pred[i : i + 1])
            for i in range(len(y_true))
        ]
        individual_bces = [
            binary_cross_entropy(y_true[i : i + 1], y_pred[i : i + 1])
            for i in range(len(y_true))
        ]

        self.assertAlmostEqual(
            mean_squared_error(y_true, y_pred),
            float(np.mean(individual_mses)),
            places=12,
        )
        self.assertAlmostEqual(
            binary_cross_entropy(y_true, y_pred),
            float(np.mean(individual_bces)),
            places=12,
        )

    def test_valid_input_and_shape_handling(self) -> None:
        # Scalar inputs
        self.assertAlmostEqual(mean_squared_error(1.0, 0.5), 0.25, places=12)
        self.assertAlmostEqual(
            binary_cross_entropy(1.0, 0.5), -math.log(0.5), places=12
        )

        # Python lists and 1D arrays
        self.assertAlmostEqual(
            mean_squared_error([1, 0], [0.5, 0.5]), 0.25, places=12
        )

        # Mismatched shapes must raise ValueError instead of silently broadcasting.
        with self.assertRaises(ValueError):
            mean_squared_error(np.array([1.0, 0.0]), np.array([[1.0], [0.0]]))
        with self.assertRaises(ValueError):
            binary_cross_entropy(np.array([1.0, 0.0]), np.array([1.0]))

        # Empty arrays
        with self.assertRaises(ValueError):
            mean_squared_error([], [])
        with self.assertRaises(ValueError):
            binary_cross_entropy([], [])

        # Non-finite values
        with self.assertRaises(ValueError):
            mean_squared_error([1.0], [np.nan])
        with self.assertRaises(ValueError):
            binary_cross_entropy([1.0], [np.inf])

        # Invalid binary labels or invalid eps in BCE
        with self.assertRaises(ValueError):
            binary_cross_entropy([1.5], [0.5])
        with self.assertRaises(ValueError):
            binary_cross_entropy([-0.1], [0.5])
        with self.assertRaises(ValueError):
            binary_cross_entropy([1.0], [0.5], eps=0.0)
        with self.assertRaises(ValueError):
            binary_cross_entropy([1.0], [0.5], eps=0.5)

    def test_loss_evaluation_preserves_network_weights(self) -> None:
        network = TransparentMLP(seed=42)
        before = network.get_parameters()

        X = np.array([[0.8, -0.4], [-0.6, 0.9]])
        Y = np.array([[1.0], [0.0]])
        Y_hat = network.forward(X).Y_hat

        mse = mean_squared_error(Y, Y_hat)
        bce = binary_cross_entropy(Y, Y_hat)

        self.assertGreater(mse, 0.0)
        self.assertGreater(bce, 0.0)

        after = network.get_parameters()
        for key in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(before[key], after[key])


if __name__ == "__main__":
    unittest.main()
