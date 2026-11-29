"""Unit tests for Milestone 1: TransparentMLP and sigmoid."""

import unittest

import numpy as np

from src.activations import sigmoid
from src.network import ForwardPass, TransparentMLP


class TestTransparentMLP(unittest.TestCase):
    """Verify parameter shapes, forward math, activation bounds, and determinism."""

    def setUp(self) -> None:
        self.network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)

    def test_parameter_dimensions(self) -> None:
        self.assertEqual(self.network.W1.shape, (2, 3))
        self.assertEqual(self.network.b1.shape, (1, 3))
        self.assertEqual(self.network.W2.shape, (3, 1))
        self.assertEqual(self.network.b2.shape, (1, 1))

        params = self.network.get_parameters()
        self.assertEqual(set(params.keys()), {"W1", "b1", "W2", "b2"})

    def test_forward_shapes_single_and_batch(self) -> None:
        single_trace = self.network.forward(np.array([0.8, -0.4]))
        self.assertIsInstance(single_trace, ForwardPass)
        self.assertEqual(single_trace.X.shape, (1, 2))
        self.assertEqual(single_trace.Z1.shape, (1, 3))
        self.assertEqual(single_trace.A1.shape, (1, 3))
        self.assertEqual(single_trace.Z2.shape, (1, 1))
        self.assertEqual(single_trace.Y_hat.shape, (1, 1))

        batch = np.array([[0.8, -0.4], [0.0, 0.0], [-1.2, 0.5]])
        batch_trace = self.network.forward(batch)
        self.assertEqual(batch_trace.X.shape, (3, 2))
        self.assertEqual(batch_trace.Z1.shape, (3, 3))
        self.assertEqual(batch_trace.A1.shape, (3, 3))
        self.assertEqual(batch_trace.Z2.shape, (3, 1))
        self.assertEqual(batch_trace.Y_hat.shape, (3, 1))

    def test_activations_within_sigmoid_range(self) -> None:
        batch = np.array([[0.8, -0.4], [-5.0, 5.0], [3.2, 1.7]])
        trace = self.network.forward(batch)

        self.assertTrue(np.all(trace.A1 > 0.0) and np.all(trace.A1 < 1.0))
        self.assertTrue(np.all(trace.Y_hat > 0.0) and np.all(trace.Y_hat < 1.0))

    def test_sigmoid_extreme_stability(self) -> None:
        self.assertAlmostEqual(float(sigmoid(0.0)), 0.5, places=12)
        extreme = sigmoid(np.array([-1000.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertEqual(extreme[0], 0.0)
        self.assertEqual(extreme[1], 1.0)

    def test_manual_forward_math_exactness(self) -> None:
        net = TransparentMLP(seed=7)
        net.W1 = np.array([[0.5, -0.5, 1.0], [1.0, 0.5, -1.0]])
        net.b1 = np.array([[0.1, -0.2, 0.0]])
        net.W2 = np.array([[1.0], [-1.0], [0.5]])
        net.b2 = np.array([[0.25]])

        x = np.array([[2.0, -1.0]])
        trace = net.forward(x)

        expected_z1 = np.array([[0.1, -1.7, 3.0]])
        expected_a1 = 1.0 / (1.0 + np.exp(-expected_z1))
        expected_z2 = expected_a1 @ net.W2 + net.b2
        expected_y = 1.0 / (1.0 + np.exp(-expected_z2))

        np.testing.assert_allclose(trace.Z1, expected_z1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace.A1, expected_a1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace.Z2, expected_z2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace.Y_hat, expected_y, rtol=1e-12, atol=1e-12)

    def test_determinism(self) -> None:
        x = np.array([0.8, -0.4])
        first = self.network.forward(x)
        second = self.network.forward(x)

        for key in ("X", "Z1", "A1", "Z2", "Y_hat"):
            np.testing.assert_array_equal(first.to_dict()[key], second.to_dict()[key])

        clone = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)
        clone_trace = clone.forward(x)
        np.testing.assert_array_equal(first.Y_hat, clone_trace.Y_hat)

        different = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=99)
        self.assertFalse(np.array_equal(self.network.W1, different.W1))

    def test_programmatic_state_and_input_validation(self) -> None:
        x = np.array([0.8, -0.4])
        trace = self.network.forward(x)

        self.assertIs(self.network.last_forward, trace)
        state = self.network.get_state()
        self.assertEqual(state["architecture"], [2, 3, 1])
        self.assertEqual(state["seed"], 42)
        self.assertEqual(set(state["parameters"].keys()), {"W1", "b1", "W2", "b2"})
        self.assertEqual(
            set(state["last_forward"].keys()), {"X", "Z1", "A1", "Z2", "Y_hat"}
        )

        with self.assertRaises(ValueError):
            self.network.forward(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            self.network.forward(np.zeros((1, 1, 2)))


if __name__ == "__main__":
    unittest.main()
