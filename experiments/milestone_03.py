"""Milestone 3 experiment: manual backpropagation and numerical gradient check."""

import numpy as np

from experiments.milestone_02 import get_milestone_02_dataset
from src.backpropagation import backpropagate, numerical_gradient_check
from src.inspect_network import print_gradient_check, print_gradients
from src.losses import binary_cross_entropy
from src.network import TransparentMLP


def run_milestone_03() -> None:
    """Compute analytical BCE gradients and verify all 13 parameters numerically."""
    network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=42)
    initial_params = network.get_parameters()
    X_dataset, Y_dataset = get_milestone_02_dataset()

    trace = network.forward(X_dataset)
    bce_loss = binary_cross_entropy(Y_dataset, trace.Y_hat)
    grads = backpropagate(network.get_parameters(), trace, Y_dataset)

    print("=" * 72)
    print("MILESTONE 3: BACKPROPAGATION & NUMERICAL GRADIENT CHECK")
    print("=" * 72)
    print(f"Architecture : {network.input_size} -> {network.hidden_size} -> {network.output_size}")
    print(f"Random Seed  : {network.seed}")
    print(f"Dataset Size : {X_dataset.shape[0]} examples, {X_dataset.shape[1]} features")
    print(f"BCE Loss     : {bce_loss:.6f}")
    print()

    print_gradients(grads)
    print()

    report = numerical_gradient_check(network, X_dataset, Y_dataset, epsilon=1e-6)
    print_gradient_check(report)
    print()

    weights_unchanged = all(
        np.array_equal(initial_params[name], network.get_parameters()[name])
        for name in ("W1", "b1", "W2", "b2")
    )
    print("=" * 72)
    print(f"Network parameters unchanged: {weights_unchanged}")
    print("=" * 72)

    if not report.passed:
        raise AssertionError(
            f"Numerical gradient check failed! "
            f"max_abs={report.max_abs_error:.3e}, max_rel={report.max_rel_error:.3e}"
        )
    if not weights_unchanged:
        raise AssertionError("Network parameters were unexpectedly modified.")


if __name__ == "__main__":
    run_milestone_03()
