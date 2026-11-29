"""Gradient-based optimizers implemented from scratch using NumPy."""

import numpy as np

from src.backpropagation import Gradients
from src.network import TransparentMLP


class GradientDescentOptimizer:
    """Full-batch vanilla gradient descent optimizer.

    Applies the update rule in-place for each trainable parameter:
        parameter -= learning_rate * gradient
    """

    def __init__(self, learning_rate: float = 0.1) -> None:
        """Initialize the optimizer with a validated positive learning rate."""
        if (
            isinstance(learning_rate, bool)
            or not np.isfinite(learning_rate)
            or learning_rate <= 0.0
        ):
            raise ValueError(
                f"learning_rate must be a finite positive number, got {learning_rate}."
            )
        self.learning_rate = float(learning_rate)

    def step(self, network: TransparentMLP, gradients: Gradients) -> None:
        """Update ``W1``, ``b1``, ``W2``, and ``b2`` in-place using ``gradients``."""
        pairs = (
            ("W1", "dW1"),
            ("b1", "db1"),
            ("W2", "dW2"),
            ("b2", "db2"),
        )

        # Validate all parameters and gradients before mutating anything.
        updates: list[tuple[np.ndarray, np.ndarray]] = []
        for param_name, grad_name in pairs:
            param = getattr(network, param_name)
            grad = getattr(gradients, grad_name)
            if param.shape != grad.shape:
                raise ValueError(
                    f"Shape mismatch for {param_name}: parameter has shape {param.shape}, "
                    f"gradient {grad_name} has shape {grad.shape}."
                )
            if not np.all(np.isfinite(grad)):
                raise ValueError(f"Gradient {grad_name} contains non-finite values.")
            updates.append((param, grad))

        for param, grad in updates:
            param -= self.learning_rate * grad
