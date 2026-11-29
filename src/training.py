"""Reusable full-batch training loop and metrics recording."""

from dataclasses import dataclass

import numpy as np

from src.backpropagation import Gradients, backpropagate
from src.losses import binary_cross_entropy
from src.network import TransparentMLP
from src.optimizers import GradientDescentOptimizer


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics recorded at the end of a single training epoch (after update).

    Attributes:
        epoch: 1-based epoch index.
        loss: Binary cross-entropy loss evaluated after the epoch's update.
        accuracy: Classification accuracy evaluated after the epoch's update.
        gradient_norm: L2 norm across all parameter gradients used in this step.
        param_grad_norms: Per-parameter L2 norms keyed by ``dW1``, ``db1``, ``dW2``, ``db2``.
    """

    epoch: int
    loss: float
    accuracy: float
    gradient_norm: float
    param_grad_norms: dict[str, float]


@dataclass(frozen=True)
class ParameterSnapshot:
    """Independent copy of network parameters captured at a specific epoch."""

    epoch: int
    parameters: dict[str, np.ndarray]

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return fresh copies of the snapped parameters."""
        return {name: arr.copy() for name, arr in self.parameters.items()}


@dataclass(frozen=True)
class TrainingHistory:
    """Structured record of a complete training run."""

    learning_rate: float
    num_epochs: int
    threshold: float
    initial_loss: float
    initial_accuracy: float
    initial_predictions: np.ndarray
    final_loss: float
    final_accuracy: float
    final_predictions: np.ndarray
    epochs: tuple[EpochMetrics, ...]
    snapshots: tuple[ParameterSnapshot, ...]

    @property
    def losses(self) -> list[float]:
        """Return post-update BCE loss for epochs ``1..num_epochs``."""
        return [record.loss for record in self.epochs]

    @property
    def accuracies(self) -> list[float]:
        """Return post-update classification accuracy for epochs ``1..num_epochs``."""
        return [record.accuracy for record in self.epochs]

    @property
    def gradient_norms(self) -> list[float]:
        """Return total gradient L2 norm for epochs ``1..num_epochs``."""
        return [record.gradient_norm for record in self.epochs]

    def to_serializable(self) -> dict[str, object]:
        """Return JSON-friendly training history and snapshots for visualization."""
        return {
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "threshold": self.threshold,
            "initial_loss": self.initial_loss,
            "initial_accuracy": self.initial_accuracy,
            "initial_predictions": self.initial_predictions.tolist(),
            "final_loss": self.final_loss,
            "final_accuracy": self.final_accuracy,
            "final_predictions": self.final_predictions.tolist(),
            "epochs": [
                {
                    "epoch": rec.epoch,
                    "loss": rec.loss,
                    "accuracy": rec.accuracy,
                    "gradient_norm": rec.gradient_norm,
                    "param_grad_norms": dict(rec.param_grad_norms),
                }
                for rec in self.epochs
            ],
            "snapshots": [
                {
                    "epoch": snap.epoch,
                    "parameters": {
                        name: arr.tolist() for name, arr in snap.parameters.items()
                    },
                }
                for snap in self.snapshots
            ],
        }


def predict_binary(y_hat: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert predicted probabilities into binary ``0``/``1`` class labels."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")
    return (np.asarray(y_hat, dtype=np.float64) >= threshold).astype(np.int64)


def compute_binary_accuracy(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute fraction of examples whose thresholded prediction matches ``y_true``."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_hat_arr = np.asarray(y_hat, dtype=np.float64)
    if y_true_arr.shape != y_hat_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true_arr.shape}, "
            f"y_hat has shape {y_hat_arr.shape}."
        )
    predicted_classes = predict_binary(y_hat_arr, threshold=threshold)
    true_classes = np.rint(y_true_arr).astype(np.int64)
    return float(np.mean(predicted_classes == true_classes))


def _compute_gradient_norms(gradients: Gradients) -> tuple[float, dict[str, float]]:
    """Compute per-parameter L2 norms and total Euclidean gradient norm."""
    grad_dict = gradients.to_dict()
    per_param = {name: float(np.linalg.norm(arr)) for name, arr in grad_dict.items()}
    total_sq = sum(float(np.sum(arr ** 2)) for arr in grad_dict.values())
    return float(np.sqrt(total_sq)), per_param


def train(
    network: TransparentMLP,
    x: np.ndarray | list[list[float]],
    y_true: np.ndarray | list[list[float]],
    optimizer: GradientDescentOptimizer,
    epochs: int,
    snapshot_interval: int | None = None,
    threshold: float = 0.5,
) -> TrainingHistory:
    """Train ``network`` using full-batch gradient descent and record history.

    At the start of training (epoch 0), initial loss, accuracy, predictions, and
    parameters are recorded. Each epoch ``1..epochs`` computes gradients on the
    current parameters, applies one optimizer step, and then evaluates loss and
    accuracy using the updated parameters so each epoch's metrics represent the
    network's state at the end of that epoch.

    Args:
        network: ``TransparentMLP`` instance to train in-place.
        x: Input dataset of shape ``(num_samples, input_size)``.
        y_true: Binary targets of shape ``(num_samples, output_size)``.
        optimizer: ``GradientDescentOptimizer`` instance.
        epochs: Number of full-batch training epochs (must be >= 1).
        snapshot_interval: Optional epoch interval for saving intermediate
            parameter snapshots. Initial (epoch 0) and final (epoch ``epochs``)
            snapshots are always recorded.
        threshold: Probability threshold for binary accuracy (default: ``0.5``).

    Returns:
        ``TrainingHistory`` containing initial/final metrics, per-epoch history,
        and independent parameter snapshots.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if snapshot_interval is not None and snapshot_interval < 1:
        raise ValueError(
            f"snapshot_interval must be >= 1 when provided, got {snapshot_interval}."
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}.")

    X_arr = np.asarray(x, dtype=np.float64)
    Y_arr = np.asarray(y_true, dtype=np.float64)
    if X_arr.ndim != 2 or Y_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays for x and y_true, got shapes {X_arr.shape} and {Y_arr.shape}."
        )
    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(
            f"Sample count mismatch: x has {X_arr.shape[0]} rows, y_true has {Y_arr.shape[0]}."
        )

    # Epoch 0: evaluate initial pre-training state.
    trace = network.forward(X_arr)
    initial_loss = binary_cross_entropy(Y_arr, trace.Y_hat)
    initial_accuracy = compute_binary_accuracy(Y_arr, trace.Y_hat, threshold=threshold)
    initial_predictions = trace.Y_hat.copy()

    snapshots: list[ParameterSnapshot] = [
        ParameterSnapshot(epoch=0, parameters=network.get_parameters())
    ]
    epoch_records: list[EpochMetrics] = []

    for epoch in range(1, epochs + 1):
        grads = backpropagate(network.get_parameters(), trace, Y_arr)
        total_grad_norm, param_grad_norms = _compute_gradient_norms(grads)

        optimizer.step(network, grads)

        # Evaluate post-update forward pass so metrics reflect end-of-epoch state.
        trace = network.forward(X_arr)
        post_loss = binary_cross_entropy(Y_arr, trace.Y_hat)
        post_accuracy = compute_binary_accuracy(Y_arr, trace.Y_hat, threshold=threshold)

        epoch_records.append(
            EpochMetrics(
                epoch=epoch,
                loss=post_loss,
                accuracy=post_accuracy,
                gradient_norm=total_grad_norm,
                param_grad_norms=param_grad_norms,
            )
        )

        should_snapshot = (epoch == epochs) or (
            snapshot_interval is not None and epoch % snapshot_interval == 0
        )
        if should_snapshot:
            snapshots.append(
                ParameterSnapshot(epoch=epoch, parameters=network.get_parameters())
            )

    final_record = epoch_records[-1]
    return TrainingHistory(
        learning_rate=optimizer.learning_rate,
        num_epochs=epochs,
        threshold=threshold,
        initial_loss=initial_loss,
        initial_accuracy=initial_accuracy,
        initial_predictions=initial_predictions,
        final_loss=final_record.loss,
        final_accuracy=final_record.accuracy,
        final_predictions=trace.Y_hat.copy(),
        epochs=tuple(epoch_records),
        snapshots=tuple(snapshots),
    )
