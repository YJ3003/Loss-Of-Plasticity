"""Milestone 2 experiment: evaluate MSE and BCE losses without training."""

import numpy as np

from src.losses import binary_cross_entropy, mean_squared_error
from src.network import TransparentMLP


def get_milestone_02_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Return the 6-example, 2-feature binary labelled dataset used in Milestones 2+."""
    X_dataset = np.array(
        [
            [0.8, -0.4],
            [-0.6, 0.9],
            [0.2, 0.7],
            [-0.9, -0.3],
            [1.0, 0.5],
            [-0.2, -0.8],
        ],
        dtype=np.float64,
    )
    Y_dataset = np.array(
        [
            [1.0],
            [0.0],
            [1.0],
            [0.0],
            [1.0],
            [0.0],
        ],
        dtype=np.float64,
    )
    return X_dataset, Y_dataset


def run_milestone_02() -> None:
    """Run forward passes on a labelled 2D binary dataset and compute MSE and BCE."""
    network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)
    initial_params = network.get_parameters()
    X_dataset, Y_dataset = get_milestone_02_dataset()

    print("=" * 72)
    print("MILESTONE 2: LOSS EVALUATION (NO TRAINING / NO WEIGHT UPDATES)")
    print("=" * 72)
    print(f"Architecture : {network.input_size} -> {network.hidden_size} -> {network.output_size}")
    print(f"Random Seed  : {network.seed}")
    print(f"Dataset Size : {X_dataset.shape[0]} examples, {X_dataset.shape[1]} features")
    print()

    per_example_mse: list[float] = []
    per_example_bce: list[float] = []

    for idx in range(X_dataset.shape[0]):
        x_sample = X_dataset[idx : idx + 1]
        y_true = Y_dataset[idx : idx + 1]

        trace = network.forward(x_sample)
        y_pred = trace.Y_hat

        mse_val = mean_squared_error(y_true, y_pred)
        bce_val = binary_cross_entropy(y_true, y_pred)

        per_example_mse.append(mse_val)
        per_example_bce.append(bce_val)

        print(
            f"Example {idx}: X=[{x_sample[0, 0]:+.2f}, {x_sample[0, 1]:+.2f}] | "
            f"y_true={int(y_true[0, 0])} | y_pred={y_pred[0, 0]:.6f} | "
            f"MSE={mse_val:.6f} | BCE={bce_val:.6f}"
        )

    batch_trace = network.forward(X_dataset)
    avg_mse = mean_squared_error(Y_dataset, batch_trace.Y_hat)
    avg_bce = binary_cross_entropy(Y_dataset, batch_trace.Y_hat)

    weights_unchanged = all(
        np.array_equal(initial_params[name], network.get_parameters()[name])
        for name in ("W1", "b1", "W2", "b2")
    )

    print()
    print("-" * 72)
    print(f"Dataset Average MSE : {avg_mse:.6f} (mean of per-example MSEs: {np.mean(per_example_mse):.6f})")
    print(f"Dataset Average BCE : {avg_bce:.6f} (mean of per-example BCEs: {np.mean(per_example_bce):.6f})")
    print(f"Parameters unchanged: {weights_unchanged}")


if __name__ == "__main__":
    run_milestone_02()
