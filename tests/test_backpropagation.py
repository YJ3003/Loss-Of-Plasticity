"""Unit tests for Milestone 3: manual backpropagation and numerical gradient checking."""

import unittest

import numpy as np

from experiments.milestone_02 import get_milestone_02_dataset
from src.backpropagation import (
    Gradients,
    backpropagate,
    compare_gradients,
    numerical_gradient_check,
)
from src.network import TransparentMLP


class TestBackpropagation(unittest.TestCase):
    """Verify shapes, finiteness, manual math, batch averaging, and gradient checking."""

    def setUp(self) -> None:
        self.network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)

    def test_gradient_shapes_and_finiteness(self) -> None:
        X = np.array([[0.8, -0.4], [-0.6, 0.9]])
        Y = np.array([[1.0], [0.0]])
        trace = self.network.forward(X)
        grads = backpropagate(self.network.get_parameters(), trace, Y)

        self.assertIsInstance(grads, Gradients)
        self.assertEqual(grads.dW1.shape, (2, 3))
        self.assertEqual(grads.db1.shape, (1, 3))
        self.assertEqual(grads.dW2.shape, (3, 1))
        self.assertEqual(grads.db2.shape, (1, 1))
        self.assertEqual(grads.dZ2.shape, (2, 1))
        self.assertEqual(grads.dA1.shape, (2, 3))
        self.assertEqual(grads.dZ1.shape, (2, 3))

        for name, arr in grads.to_dict().items():
            self.assertTrue(np.all(np.isfinite(arr)), f"{name} contains non-finite values.")

    def test_manual_derivative_calculation_single_example(self) -> None:
        net = TransparentMLP(seed=7)
        net.W1 = np.array([[0.5, -0.5, 1.0], [1.0, 0.5, -1.0]])
        net.b1 = np.array([[0.1, -0.2, 0.0]])
        net.W2 = np.array([[1.0], [-1.0], [0.5]])
        net.b2 = np.array([[0.25]])

        X = np.array([[2.0, -1.0]])
        Y = np.array([[1.0]])
        trace = net.forward(X)
        grads = backpropagate(net.get_parameters(), trace, Y)

        # Manual step-by-step chain rule (N = 1):
        expected_dZ2 = trace.Y_hat - Y
        expected_dW2 = trace.A1.T @ expected_dZ2
        expected_db2 = expected_dZ2.copy()
        expected_dA1 = expected_dZ2 @ net.W2.T
        expected_dZ1 = expected_dA1 * trace.A1 * (1.0 - trace.A1)
        expected_dW1 = X.T @ expected_dZ1
        expected_db1 = expected_dZ1.copy()

        np.testing.assert_allclose(grads.dZ2, expected_dZ2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.dW2, expected_dW2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.db2, expected_db2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.dA1, expected_dA1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.dZ1, expected_dZ1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.dW1, expected_dW1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(grads.db1, expected_db1, rtol=1e-12, atol=1e-12)

    def test_batch_gradient_averaging(self) -> None:
        X, Y = get_milestone_02_dataset()
        params = self.network.get_parameters()

        batch_trace = self.network.forward(X)
        batch_grads = backpropagate(params, batch_trace, Y)

        per_sample_grads = [
            backpropagate(params, self.network.forward(X[i : i + 1]), Y[i : i + 1])
            for i in range(X.shape[0])
        ]

        for key in ("dW1", "db1", "dW2", "db2"):
            mean_single = np.mean([g.to_dict()[key] for g in per_sample_grads], axis=0)
            np.testing.assert_allclose(
                batch_grads.to_dict()[key], mean_single, rtol=1e-12, atol=1e-12
            )

    def test_numerical_gradient_check_all_13_parameters(self) -> None:
        X, Y = get_milestone_02_dataset()

        # Check across the full 6-example batch.
        batch_report = numerical_gradient_check(
            self.network, X, Y, epsilon=1e-6, abs_tol=1e-7, rel_tol=1e-6
        )
        self.assertEqual(batch_report.num_parameters_checked, 13)
        self.assertTrue(
            batch_report.passed,
            f"Batch gradient check failed: max_abs={batch_report.max_abs_error}, "
            f"max_rel={batch_report.max_rel_error}",
        )

        # Check on a single sample as well.
        single_report = numerical_gradient_check(
            self.network, X[:1], Y[:1], epsilon=1e-6, abs_tol=1e-7, rel_tol=1e-6
        )
        self.assertEqual(single_report.num_parameters_checked, 13)
        self.assertTrue(single_report.passed)

    def test_gradient_check_detects_corrupted_gradients(self) -> None:
        X, Y = get_milestone_02_dataset()
        report = numerical_gradient_check(self.network, X, Y, epsilon=1e-6)
        corrupted = Gradients(
            dW1=report.analytical.dW1 + 0.01,
            db1=report.analytical.db1,
            dW2=report.analytical.dW2,
            db2=report.analytical.db2,
            dZ2=report.analytical.dZ2,
            dA1=report.analytical.dA1,
            dZ1=report.analytical.dZ1,
        )
        broken_report = compare_gradients(
            analytical=corrupted,
            numerical=report.numerical,
            epsilon=1e-6,
            abs_tol=1e-7,
            rel_tol=1e-6,
        )
        self.assertFalse(broken_report.passed)
        self.assertGreater(broken_report.max_abs_error, 1e-3)

    def test_backprop_and_grad_check_preserve_parameters(self) -> None:
        X, Y = get_milestone_02_dataset()
        before_params = self.network.get_parameters()
        trace = self.network.forward(X)

        _ = backpropagate(self.network.get_parameters(), trace, Y)
        _ = numerical_gradient_check(self.network, X, Y, epsilon=1e-6)

        after_params = self.network.get_parameters()
        for key in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(before_params[key], after_params[key])
        self.assertIs(self.network.last_forward, trace)

    def test_backprop_validation_errors(self) -> None:
        X = np.array([[0.8, -0.4], [-0.6, 0.9]])
        trace = self.network.forward(X)
        params = self.network.get_parameters()

        # Mismatched label shape
        with self.assertRaises(ValueError):
            backpropagate(params, trace, np.array([1.0, 0.0]))
        # Out-of-range label for BCE
        with self.assertRaises(ValueError):
            backpropagate(params, trace, np.array([[1.5], [0.0]]))
        # Missing parameter
        with self.assertRaises(ValueError):
            backpropagate({"W1": params["W1"]}, trace, np.array([[1.0], [0.0]]))
        # Wrong parameter shape
        bad_params = dict(params)
        bad_params["W2"] = np.zeros((2, 1))
        with self.assertRaises(ValueError):
            backpropagate(bad_params, trace, np.array([[1.0], [0.0]]))


if __name__ == "__main__":
    unittest.main()
