"""Milestone 4 experiment: validate full-batch gradient descent on XOR.

Note: XOR is an educational synthetic validation check to verify that forward
propagation, BCE loss, manual backpropagation, and gradient descent work
together end-to-end. It is not a benchmark or research evidence.
"""

import numpy as np

from src.network import TransparentMLP
from src.optimizers import GradientDescentOptimizer
from src.training import predict_binary, train


def _format_xor_predictions(
    x: np.ndarray,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    threshold: float,
) -> list[str]:
    """Build readable per-sample XOR prediction rows."""
    pred_classes = predict_binary(y_hat, threshold=threshold)
    rows = []
    for idx in range(x.shape[0]):
        x0, x1 = int(x[idx, 0]), int(x[idx, 1])
        target = int(y_true[idx, 0])
        prob = float(y_hat[idx, 0])
        pred_cls = int(pred_classes[idx, 0])
        match = "OK" if pred_cls == target else "WRONG"
        rows.append(
            f"  X=[{x0}, {x1}] -> target={target}, y_hat={prob:.6f}, "
            f"pred={pred_cls} [{match}]"
        )
    return rows


def run_milestone_04() -> None:
    """Train the 2-3-1 sigmoid MLP on XOR using full-batch gradient descent."""
    X_xor = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    Y_xor = np.array(
        [
            [0.0],
            [1.0],
            [1.0],
            [0.0],
        ],
        dtype=np.float64,
    )

    seed = 42
    learning_rate = 1.0
    epochs = 5000
    snapshot_interval = 1000
    threshold = 0.5

    network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=seed)
    optimizer = GradientDescentOptimizer(learning_rate=learning_rate)

    history = train(
        network=network,
        x=X_xor,
        y_true=Y_xor,
        optimizer=optimizer,
        epochs=epochs,
        snapshot_interval=snapshot_interval,
        threshold=threshold,
    )

    all_correct = bool(
        np.array_equal(
            predict_binary(history.final_predictions, threshold=threshold),
            Y_xor.astype(np.int64),
        )
    )

    print("=" * 72)
    print("MILESTONE 4: FULL-BATCH GRADIENT DESCENT VALIDATION ON XOR")
    print("=" * 72)
    print(f"Architecture  : {network.input_size} -> {network.hidden_size} -> {network.output_size} (sigmoid)")
    print(f"Random Seed   : {seed}")
    print(f"Learning Rate : {learning_rate}")
    print(f"Epochs        : {epochs}")
    print(f"Threshold     : {threshold}")
    print(f"Snapshots     : {len(history.snapshots)} saved (interval={snapshot_interval})")
    print()
    print(f"Initial Loss  : {history.initial_loss:.6f} | Initial Accuracy: {history.initial_accuracy:.2%}")
    print(f"Final Loss    : {history.final_loss:.6f} | Final Accuracy  : {history.final_accuracy:.2%}")
    print()
    print("Predictions Before Training:")
    for line in _format_xor_predictions(X_xor, Y_xor, history.initial_predictions, threshold):
        print(line)
    print()
    print("Predictions After Training:")
    for line in _format_xor_predictions(X_xor, Y_xor, history.final_predictions, threshold):
        print(line)
    print()
    print(f"All XOR classifications correct: {all_correct}")
    print()
    print("Training Progress Summary (post-update metrics):")
    checkpoint_epochs = {1, 500, 1000, 2000, 3000, 4000, 5000}
    print(f"  Epoch    0 (init): loss={history.initial_loss:.6f}, acc={history.initial_accuracy:.2%}")
    for rec in history.epochs:
        if rec.epoch in checkpoint_epochs:
            print(
                f"  Epoch {rec.epoch:>4d}       : loss={rec.loss:.6f}, "
                f"acc={rec.accuracy:.2%}, grad_norm={rec.gradient_norm:.6f}"
            )


if __name__ == "__main__":
    run_milestone_04()
