"""Milestone 1 experiment: deterministic forward pass on a transparent 2-3-1 MLP."""

import numpy as np

from src.inspect_network import print_forward_pass, print_network_summary
from src.network import TransparentMLP


def run_milestone_01() -> None:
    """Initialize a 2-3-1 MLP, run one forward pass, and verify determinism."""
    seed = 42
    network = TransparentMLP(input_size=2, hidden_size=3, output_size=1, seed=seed)

    example_input = np.array([0.8, -0.4], dtype=np.float64)

    print_network_summary(network)
    print()

    trace_first = network.forward(example_input)
    print_forward_pass(trace_first)
    print()

    # Verify programmatic access and exact determinism across repeated passes.
    trace_second = network.forward(example_input)
    is_deterministic = all(
        np.array_equal(trace_first.to_dict()[key], trace_second.to_dict()[key])
        for key in ("X", "Z1", "A1", "Z2", "Y_hat")
    )

    print("=" * 72)
    print("PROGRAMMATIC ACCESS & DETERMINISM CHECK")
    print("=" * 72)
    print(f"Direct prediction Y_hat[0, 0] : {trace_first.Y_hat[0, 0]:.10f}")
    print(f"Repeated pass identical       : {is_deterministic}")


if __name__ == "__main__":
    run_milestone_01()
