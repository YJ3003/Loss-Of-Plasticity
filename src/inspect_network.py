"""Readable inspection and formatting utilities for TransparentMLP.

This module reads arrays from ``TransparentMLP`` and ``ForwardPass`` without
embedding any model math or modifying network state.
"""

import numpy as np

from src.backpropagation import GradientCheckReport, Gradients
from src.network import ForwardPass, TransparentMLP


def _format_array_summary(name: str, arr: np.ndarray, role: str) -> list[str]:
    """Build header lines describing an array's name, shape, ndim, and size."""
    kind = "matrix" if arr.ndim == 2 and min(arr.shape) > 1 else "vector"
    return [
        f"{name} ({role}) -> shape={arr.shape}, ndim={arr.ndim}, "
        f"elements={arr.size} [{kind}]",
        f"  raw array:\n{_indent_block(np.array2string(arr, precision=6, suppress_small=False), 4)}",
    ]


def _indent_block(text: str, spaces: int) -> str:
    """Indent every line of a multi-line string."""
    prefix = " " * spaces
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def _format_layer_mappings(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    names: tuple[str, str, str, str],
    roles: tuple[str, str, str, str],
    value_kind: str,
) -> list[str]:
    """Format Layer 1 and Layer 2 matrices, vectors, dimensions, and neuron breakdowns."""
    n_w1, n_b1, n_w2, n_b2 = names
    r_w1, r_b1, r_w2, r_b2 = roles
    input_size, hidden_size = w1.shape
    output_size = w2.shape[1]

    lines = ["--- Layer 1: Input -> Hidden ---"]
    lines.extend(_format_array_summary(n_w1, w1, r_w1))
    lines.append(f"  per-neuron {value_kind}s:")
    for h_idx in range(hidden_size):
        incoming = ", ".join(
            f"input_{i}={w1[i, h_idx]:+.6f}" for i in range(input_size)
        )
        lines.append(f"    hidden_neuron_{h_idx}: [{incoming}]")

    lines.append("")
    lines.extend(_format_array_summary(n_b1, b1, r_b1))
    lines.append(f"  per-neuron {value_kind}es:" if value_kind == "bias" else f"  per-neuron {value_kind}s:")
    for h_idx in range(hidden_size):
        lines.append(f"    hidden_neuron_{h_idx}: {b1[0, h_idx]:+.6f}")

    lines.append("")
    lines.append("--- Layer 2: Hidden -> Output ---")
    lines.extend(_format_array_summary(n_w2, w2, r_w2))
    lines.append(f"  per-neuron {value_kind}s:")
    for o_idx in range(output_size):
        incoming = ", ".join(
            f"hidden_{h}={w2[h, o_idx]:+.6f}" for h in range(hidden_size)
        )
        lines.append(f"    output_neuron_{o_idx}: [{incoming}]")

    lines.append("")
    lines.extend(_format_array_summary(n_b2, b2, r_b2))
    lines.append(f"  per-neuron {value_kind}es:" if value_kind == "bias" else f"  per-neuron {value_kind}s:")
    for o_idx in range(output_size):
        lines.append(f"    output_neuron_{o_idx}: {b2[0, o_idx]:+.6f}")

    return lines


def format_parameters(network: TransparentMLP) -> str:
    """Format all network parameters, dimensions, and per-neuron mappings."""
    params = network.get_parameters()
    lines = [
        "=" * 72,
        "NETWORK ARCHITECTURE & PARAMETERS",
        "=" * 72,
        f"Architecture : {network.input_size} input -> "
        f"{network.hidden_size} hidden -> {network.output_size} output",
        f"Activation   : sigmoid (hidden & output)",
        f"Random Seed  : {network.seed}",
        "",
    ]
    lines.extend(
        _format_layer_mappings(
            params["W1"],
            params["b1"],
            params["W2"],
            params["b2"],
            names=("W1", "b1", "W2", "b2"),
            roles=(
                "Input-to-hidden weights",
                "Hidden-layer biases",
                "Hidden-to-output weights",
                "Output-layer bias",
            ),
            value_kind="weight/bias",
        )
    )
    return "\n".join(lines)


def format_forward_pass(trace: ForwardPass) -> str:
    """Format every intermediate tensor and per-neuron value from a forward pass."""
    batch_size, input_dim = trace.X.shape
    hidden_dim = trace.Z1.shape[1]
    output_dim = trace.Z2.shape[1]

    lines = [
        "=" * 72,
        "FORWARD PROPAGATION TRACE",
        "=" * 72,
        "Tensor Shapes:",
        f"  X     (input)                 : {trace.X.shape}",
        f"  Z1    (hidden pre-activation) : {trace.Z1.shape}  [Z1 = X @ W1 + b1]",
        f"  A1    (hidden activation)     : {trace.A1.shape}  [A1 = sigmoid(Z1)]",
        f"  Z2    (output pre-activation) : {trace.Z2.shape}  [Z2 = A1 @ W2 + b2]",
        f"  Y_hat (final prediction)      : {trace.Y_hat.shape}  [Y_hat = sigmoid(Z2)]",
    ]

    for sample_idx in range(batch_size):
        lines.append("")
        lines.append(f"--- Sample {sample_idx} ---")

        lines.append("Input Layer (X):")
        for i in range(input_dim):
            lines.append(f"  input_neuron_{i}: {trace.X[sample_idx, i]:+.6f}")

        lines.append("Hidden Layer (Z1 -> A1 = sigmoid(Z1)):")
        for h in range(hidden_dim):
            z_val = trace.Z1[sample_idx, h]
            a_val = trace.A1[sample_idx, h]
            lines.append(
                f"  hidden_neuron_{h}: Z1={z_val:+.6f}  |  A1={a_val:.6f}"
            )

        lines.append("Output Layer (Z2 -> Y_hat = sigmoid(Z2)):")
        for o in range(output_dim):
            z_val = trace.Z2[sample_idx, o]
            y_val = trace.Y_hat[sample_idx, o]
            lines.append(
                f"  output_neuron_{o}: Z2={z_val:+.6f}  |  Y_hat={y_val:.6f}"
            )

    return "\n".join(lines)


def print_network_summary(network: TransparentMLP) -> None:
    """Print network architecture, parameter dimensions, and weights/biases."""
    print(format_parameters(network))


def print_forward_pass(trace: ForwardPass) -> None:
    """Print all intermediate and final values of a forward pass."""
    print(format_forward_pass(trace))


def format_gradients(grads: Gradients) -> str:
    """Format all gradient matrices, vectors, dimensions, and per-neuron mappings."""
    lines = [
        "=" * 72,
        "BACKPROPAGATION GRADIENTS (dL / dParameter)",
        "=" * 72,
        f"Batch Error Tensor Shapes: dZ2={grads.dZ2.shape}, "
        f"dA1={grads.dA1.shape}, dZ1={grads.dZ1.shape}",
        "",
    ]
    lines.extend(
        _format_layer_mappings(
            grads.dW1,
            grads.db1,
            grads.dW2,
            grads.db2,
            names=("dW1", "db1", "dW2", "db2"),
            roles=(
                "Gradient w.r.t. input-to-hidden weights",
                "Gradient w.r.t. hidden-layer biases",
                "Gradient w.r.t. hidden-to-output weights",
                "Gradient w.r.t. output-layer bias",
            ),
            value_kind="gradient",
        )
    )
    return "\n".join(lines)


def print_gradients(grads: Gradients) -> None:
    """Print all parameter gradients and their per-neuron breakdowns."""
    print(format_gradients(grads))


def format_gradient_check(report: GradientCheckReport) -> str:
    """Format numerical gradient-checking comparisons and error summary."""
    lines = [
        "=" * 72,
        "NUMERICAL GRADIENT CHECK (CENTRAL FINITE DIFFERENCES)",
        "=" * 72,
        f"Epsilon            : {report.epsilon:.1e}",
        f"Parameters Checked : {report.num_parameters_checked}",
        f"Tolerances         : abs <= {report.abs_tol:.1e}, rel <= {report.rel_tol:.1e}",
        "",
        "Param   Index   Connection / Neuron           Analytical     Numerical      Abs Err      Rel Err",
        "-" * 96,
    ]
    for entry in report.entries:
        lines.append(
            f"{entry.param_name:<6}  {str(entry.index):<6}  {entry.label:<28}  "
            f"{entry.analytical:+.8f}  {entry.numerical:+.8f}  "
            f"{entry.abs_error:.3e}  {entry.rel_error:.3e}"
        )

    lines.extend(
        [
            "-" * 96,
            f"Max Absolute Error : {report.max_abs_error:.6e}",
            f"Max Relative Error : {report.max_rel_error:.6e}",
            f"Status             : {'PASSED' if report.passed else 'FAILED'}",
        ]
    )
    return "\n".join(lines)


def print_gradient_check(report: GradientCheckReport) -> None:
    """Print the numerical gradient-check table and pass/fail summary."""
    print(format_gradient_check(report))
