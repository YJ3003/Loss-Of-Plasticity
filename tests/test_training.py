"""Unit tests for Milestone 4: full-batch training loop and XOR convergence."""

import unittest

import numpy as np

from src.losses import binary_cross_entropy
from src.network import TransparentMLP
from src.optimizers import GradientDescentOptimizer
from src.training import (
    TrainingHistory,
    compute_binary_accuracy,
    predict_binary,
    train,
)


class TestTrainingLoop(unittest.TestCase):
    """Verify full-batch gradient descent training, metrics, and snapshot safety."""

    def setUp(self) -> None:
        self.X_xor = np.array(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
            dtype=np.float64,
        )
        self.Y_xor = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    def test_xor_convergence_and_parameter_updates(self) -> None:
        network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)
        initial_params = network.get_parameters()
        optimizer = GradientDescentOptimizer(learning_rate=1.0)

        history = train(
            network=network,
            x=self.X_xor,
            y_true=self.Y_xor,
            optimizer=optimizer,
            epochs=5000,
            snapshot_interval=1000,
            threshold=0.5,
        )

        self.assertIsInstance(history, TrainingHistory)
        self.assertLess(history.final_loss, history.initial_loss)
        self.assertLess(history.final_loss, 0.05)
        self.assertEqual(history.final_accuracy, 1.0)

        final_classes = predict_binary(history.final_predictions, threshold=0.5)
        np.testing.assert_array_equal(final_classes, self.Y_xor.astype(np.int64))

        # Every parameter tensor must have changed from its initial state.
        final_params = network.get_parameters()
        for name in ("W1", "b1", "W2", "b2"):
            self.assertFalse(np.array_equal(initial_params[name], final_params[name]))

    def test_training_history_metrics_and_post_update_measurement(self) -> None:
        network = TransparentMLP(seed=42)
        optimizer = GradientDescentOptimizer(learning_rate=1.0)

        history = train(
            network=network,
            x=self.X_xor,
            y_true=self.Y_xor,
            optimizer=optimizer,
            epochs=25,
            snapshot_interval=10,
        )

        self.assertEqual(len(history.epochs), 25)
        self.assertEqual(history.epochs[0].epoch, 1)
        self.assertEqual(history.epochs[-1].epoch, 25)
        self.assertEqual(len(history.losses), 25)
        self.assertEqual(len(history.accuracies), 25)
        self.assertEqual(len(history.gradient_norms), 25)

        for record in history.epochs:
            self.assertGreater(record.gradient_norm, 0.0)
            self.assertTrue(np.isfinite(record.loss))
            self.assertEqual(set(record.param_grad_norms.keys()), {"dW1", "db1", "dW2", "db2"})

        # Verify final_loss and final_accuracy match evaluating the updated network directly.
        post_trace = network.forward(self.X_xor)
        self.assertAlmostEqual(
            history.final_loss,
            binary_cross_entropy(self.Y_xor, post_trace.Y_hat),
            places=12,
        )
        self.assertAlmostEqual(
            history.final_accuracy,
            compute_binary_accuracy(self.Y_xor, post_trace.Y_hat, threshold=0.5),
            places=12,
        )

    def test_snapshots_are_independent_copies(self) -> None:
        network = TransparentMLP(seed=42)
        expected_initial = network.get_parameters()
        optimizer = GradientDescentOptimizer(learning_rate=1.0)

        history = train(
            network=network,
            x=self.X_xor,
            y_true=self.Y_xor,
            optimizer=optimizer,
            epochs=25,
            snapshot_interval=10,
        )

        # Expect snapshots at epochs 0 (initial), 10, 20, and 25 (final).
        self.assertEqual([s.epoch for s in history.snapshots], [0, 10, 20, 25])

        initial_snap = history.snapshots[0]
        final_snap = history.snapshots[-1]

        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(initial_snap.parameters[name], expected_initial[name])
            np.testing.assert_array_equal(final_snap.parameters[name], network.get_parameters()[name])
            self.assertFalse(
                np.array_equal(initial_snap.parameters[name], final_snap.parameters[name])
            )

        # Mutating an array returned by to_dict() must not alter the snapshot or network.
        copy_dict = initial_snap.to_dict()
        copy_dict["W1"][0, 0] = 999.0
        self.assertNotEqual(initial_snap.parameters["W1"][0, 0], 999.0)
        self.assertNotEqual(network.W1[0, 0], 999.0)

    def test_prediction_and_accuracy_helpers(self) -> None:
        y_true = np.array([[0.0], [1.0], [1.0], [0.0]])
        y_hat = np.array([[0.49], [0.50], [0.85], [0.51]])

        classes = predict_binary(y_hat, threshold=0.5)
        np.testing.assert_array_equal(classes, np.array([[0], [1], [1], [1]]))
        self.assertAlmostEqual(compute_binary_accuracy(y_true, y_hat, threshold=0.5), 0.75)

    def test_training_input_validation(self) -> None:
        network = TransparentMLP(seed=42)
        optimizer = GradientDescentOptimizer(learning_rate=0.5)

        with self.assertRaises(ValueError):
            train(network, self.X_xor, self.Y_xor, optimizer, epochs=0)
        with self.assertRaises(ValueError):
            train(network, self.X_xor, self.Y_xor, optimizer, epochs=5, snapshot_interval=0)
        with self.assertRaises(ValueError):
            train(network, self.X_xor[:3], self.Y_xor, optimizer, epochs=5)


if __name__ == "__main__":
    unittest.main()
