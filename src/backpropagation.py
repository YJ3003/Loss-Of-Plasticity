"""Manual backpropagation and numerical gradient checking using NumPy.

This module implements analytical gradient calculation via the chain rule
for a 2-layer sigmoid MLP with Binary Cross-Entropy (BCE) loss. It is kept
separate from ``TransparentMLP.forward`` and ``src.losses`` and never updates
network weights or biases.
"""

from dataclasses import dataclass

import numpy as np

from src.losses import binary_cross_entropy
from src.network import ForwardPass, TransparentMLP


@dataclass(frozen=True)
class Gradients:
    """Immutable container for analytical gradients with respect to parameters.

    Attributes:
        dW1: Gradient of loss w.r.t. ``W1``, shape ``(input_size, hidden_size)``.
        db1: Gradient of loss w.r.t. ``b1``, shape ``(1, hidden_size)``.
        dW2: Gradient of loss w.r.t. ``W2``, shape ``(hidden_size, output_size)``.
        db2: Gradient of loss w.r.t. ``b2``, shape ``(1, output_size)``.
        dZ2: Output pre-activation error ``(Y_hat - Y) / N``, shape ``(N, output_size)``.
        dA1: Hidden activation error ``dZ2 @ W2.T``, shape ``(N, hidden_size)``.
        dZ1: Hidden pre-activation error ``dA1 * A1 * (1 - A1)``, shape ``(N, hidden_size)``.
    """

    dW1: np.ndarray
    db1: np.ndarray
    dW2: np.ndarray
    db2: np.ndarray
    dZ2: np.ndarray
    dA1: np.ndarray
    dZ1: np.ndarray

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return copies of all parameter gradient arrays keyed by name."""
        return {
            "dW1": self.dW1.copy(),
            "db1": self.db1.copy(),
            "dW2": self.dW2.copy(),
            "db2": self.db2.copy(),
        }

    def to_serializable(self) -> dict[str, dict[str, object]]:
        """Return JSON-friendly parameter gradients and shapes."""
        return {
            name: {"shape": list(arr.shape), "values": arr.tolist()}
            for name, arr in self.to_dict().items()
        }


@dataclass(frozen=True)
class GradientCheckEntry:
    """Comparison between analytical and numerical gradient for one scalar parameter."""

    param_name: str
    index: tuple[int, ...]
    label: str
    analytical: float
    numerical: float
    abs_error: float
    rel_error: float


@dataclass(frozen=True)
class GradientCheckReport:
    """Full numerical gradient-checking summary across all trainable parameters."""

    epsilon: float
    abs_tol: float
    rel_tol: float
    num_parameters_checked: int
    max_abs_error: float
    max_rel_error: float
    passed: bool
    analytical: Gradients
    numerical: Gradients
    entries: tuple[GradientCheckEntry, ...]


def _validate_backprop_inputs(
    parameters: dict[str, np.ndarray],
    forward_pass: ForwardPass,
    y_true: np.ndarray | list[float] | list[list[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate parameter shapes and ground-truth labels against the forward trace."""
    required_keys = ("W1", "b1", "W2", "b2")
    missing = [k for k in required_keys if k not in parameters]
    if missing:
        raise ValueError(f"Missing required parameters: {missing}.")

    W1 = np.asarray(parameters["W1"], dtype=np.float64)
    b1 = np.asarray(parameters["b1"], dtype=np.float64)
    W2 = np.asarray(parameters["W2"], dtype=np.float64)
    b2 = np.asarray(parameters["b2"], dtype=np.float64)

    input_size = forward_pass.X.shape[1]
    hidden_size = forward_pass.A1.shape[1]
    output_size = forward_pass.Y_hat.shape[1]

    expected_shapes = {
        "W1": (input_size, hidden_size),
        "b1": (1, hidden_size),
        "W2": (hidden_size, output_size),
        "b2": (1, output_size),
    }
    actual_arrays = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    for name, expected in expected_shapes.items():
        if actual_arrays[name].shape != expected:
            raise ValueError(
                f"Parameter {name} has shape {actual_arrays[name].shape}, "
                f"expected {expected}."
            )

    y_arr = np.asarray(y_true, dtype=np.float64)
    if y_arr.shape != forward_pass.Y_hat.shape:
        raise ValueError(
            f"Label shape mismatch: expected {forward_pass.Y_hat.shape}, "
            f"got {y_arr.shape}."
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Labels y_true must contain only finite numerical values.")
    if np.any((y_arr < 0.0) | (y_arr > 1.0)):
        raise ValueError("Labels y_true for BCE backpropagation must lie in [0, 1].")

    return W2, y_arr


def backpropagate(
    parameters: dict[str, np.ndarray],
    forward_pass: ForwardPass,
    y_true: np.ndarray | list[float] | list[list[float]],
) -> Gradients:
    """Compute exact loss gradients via manual backpropagation (sigmoid + BCE).

    Follows the batch-averaged BCE loss convention (mean over ``N`` samples):
        dZ2 = (Y_hat - Y) / N
        dW2 = A1.T @ dZ2
        db2 = sum(dZ2, axis=0, keepdims=True)
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * A1 * (1 - A1)
        dW1 = X.T @ dZ1
        db1 = sum(dZ1, axis=0, keepdims=True)

    Args:
        parameters: Mapping containing ``W1``, ``b1``, ``W2``, ``b2``.
        forward_pass: Cached forward tensors ``X``, ``Z1``, ``A1``, ``Z2``, ``Y_hat``.
        y_true: Ground-truth labels with the same shape as ``forward_pass.Y_hat``.

    Returns:
        ``Gradients`` containing ``dW1``, ``db1``, ``dW2``, ``db2`` and layer errors.
    """
    W2, Y = _validate_backprop_inputs(parameters, forward_pass, y_true)

    X = forward_pass.X
    A1 = forward_pass.A1
    Y_hat = forward_pass.Y_hat
    batch_size = X.shape[0]

    # Output layer error (averaged over batch size so all downstream gradients match mean BCE).
    dZ2 = (Y_hat - Y) / float(batch_size)

    # Output layer parameter gradients.
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Propagate error backward into the hidden layer.
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * A1 * (1.0 - A1)

    # First layer parameter gradients.
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return Gradients(
        dW1=dW1,
        db1=db1,
        dW2=dW2,
        db2=db2,
        dZ2=dZ2,
        dA1=dA1,
        dZ1=dZ1,
    )


def _describe_scalar_parameter(name: str, idx: tuple[int, ...]) -> str:
    """Return a human-readable connection or neuron label for a parameter entry."""
    if name == "W1":
        return f"input_{idx[0]} -> hidden_{idx[1]}"
    if name == "b1":
        return f"hidden_{idx[1]} bias"
    if name == "W2":
        return f"hidden_{idx[0]} -> output_{idx[1]}"
    if name == "b2":
        return f"output_{idx[1]} bias"
    return f"{name}{idx}"


def compare_gradients(
    analytical: Gradients,
    numerical: Gradients,
    epsilon: float,
    abs_tol: float = 1e-7,
    rel_tol: float = 1e-6,
) -> GradientCheckReport:
    """Compare analytical and numerical gradient objects across every scalar parameter."""
    analytical_dict = analytical.to_dict()
    numerical_dict = numerical.to_dict()
    entries: list[GradientCheckEntry] = []

    for param_key, grad_key in (
        ("W1", "dW1"),
        ("b1", "db1"),
        ("W2", "dW2"),
        ("b2", "db2"),
    ):
        a_arr = analytical_dict[grad_key]
        n_arr = numerical_dict[grad_key]
        if a_arr.shape != n_arr.shape:
            raise ValueError(
                f"Shape mismatch for {grad_key}: analytical {a_arr.shape} vs numerical {n_arr.shape}."
            )

        for idx in np.ndindex(a_arr.shape):
            a_val = float(a_arr[idx])
            n_val = float(n_arr[idx])
            abs_err = abs(a_val - n_val)
            denom = max(abs(a_val), abs(n_val), 1e-12)
            rel_err = 0.0 if abs_err == 0.0 else abs_err / denom
            entries.append(
                GradientCheckEntry(
                    param_name=param_key,
                    index=idx,
                    label=_describe_scalar_parameter(param_key, idx),
                    analytical=a_val,
                    numerical=n_val,
                    abs_error=abs_err,
                    rel_error=rel_err,
                )
            )

    max_abs_error = max(entry.abs_error for entry in entries)
    max_rel_error = max(entry.rel_error for entry in entries)
    passed = (max_abs_error <= abs_tol) and (max_rel_error <= rel_tol)

    return GradientCheckReport(
        epsilon=epsilon,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
        num_parameters_checked=len(entries),
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        passed=passed,
        analytical=analytical,
        numerical=numerical,
        entries=tuple(entries),
    )


def numerical_gradient_check(
    network: TransparentMLP,
    x: np.ndarray | list[float] | list[list[float]],
    y_true: np.ndarray | list[float] | list[list[float]],
    epsilon: float = 1e-6,
    abs_tol: float = 1e-7,
    rel_tol: float = 1e-6,
) -> GradientCheckReport:
    """Verify analytical backpropagation gradients using central finite differences.

    For each scalar weight or bias ``w``:
        dL/dw ≈ [L(w + epsilon) - L(w - epsilon)] / (2 * epsilon)

    Restores every perturbed parameter and the cached ``last_forward`` state
    after evaluation so the network remains completely unmodified.
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}.")

    previous_forward = network.last_forward
    trace = network.forward(x)
    analytical = backpropagate(network.get_parameters(), trace, y_true)

    numerical_arrays = {
        "dW1": np.zeros_like(network.W1),
        "db1": np.zeros_like(network.b1),
        "dW2": np.zeros_like(network.W2),
        "db2": np.zeros_like(network.b2),
    }

    param_map = (
        ("W1", "dW1", network.W1),
        ("b1", "db1", network.b1),
        ("W2", "dW2", network.W2),
        ("b2", "db2", network.b2),
    )

    try:
        for _, grad_key, param_arr in param_map:
            grad_out = numerical_arrays[grad_key]
            for idx in np.ndindex(param_arr.shape):
                original_val = float(param_arr[idx])
                try:
                    param_arr[idx] = original_val + epsilon
                    loss_plus = binary_cross_entropy(y_true, network.forward(x).Y_hat)

                    param_arr[idx] = original_val - epsilon
                    loss_minus = binary_cross_entropy(y_true, network.forward(x).Y_hat)

                    grad_out[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)
                finally:
                    param_arr[idx] = original_val
    finally:
        network.last_forward = previous_forward

    numerical = Gradients(
        dW1=numerical_arrays["dW1"],
        db1=numerical_arrays["db1"],
        dW2=numerical_arrays["dW2"],
        db2=numerical_arrays["db2"],
        dZ2=analytical.dZ2.copy(),
        dA1=analytical.dA1.copy(),
        dZ1=analytical.dZ1.copy(),
    )

    return compare_gradients(
        analytical=analytical,
        numerical=numerical,
        epsilon=epsilon,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
    )
