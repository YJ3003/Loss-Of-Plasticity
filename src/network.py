"""Transparent Multi-Layer Perceptron (MLP) implemented from scratch with NumPy.

This module contains the pure mathematical model and forward-propagation engine.
It intentionally avoids printing, plotting, or UI code so any inspection utility
or future visualization layer can read parameters and intermediate values cleanly.
"""

from dataclasses import dataclass

import numpy as np

from src.activations import sigmoid


@dataclass(frozen=True)
class ForwardPass:
    """Immutable record of all tensors produced during one forward pass.

    Attributes:
        X: Input batch of shape ``(batch_size, 2)``.
        Z1: Hidden-layer pre-activation of shape ``(batch_size, 3)``.
        A1: Hidden-layer activation of shape ``(batch_size, 3)``.
        Z2: Output-layer pre-activation of shape ``(batch_size, 1)``.
        Y_hat: Output-layer prediction of shape ``(batch_size, 1)``.
    """

    X: np.ndarray
    Z1: np.ndarray
    A1: np.ndarray
    Z2: np.ndarray
    Y_hat: np.ndarray

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return copies of all forward-pass arrays keyed by symbol name."""
        return {
            "X": self.X.copy(),
            "Z1": self.Z1.copy(),
            "A1": self.A1.copy(),
            "Z2": self.Z2.copy(),
            "Y_hat": self.Y_hat.copy(),
        }

    def to_serializable(self) -> dict[str, dict[str, object]]:
        """Return JSON-friendly data and shapes for downstream consumers."""
        return {
            name: {"shape": list(arr.shape), "values": arr.tolist()}
            for name, arr in self.to_dict().items()
        }


class TransparentMLP:
    """A small, inspectable 2-3-1 MLP with sigmoid activations.

    Architecture:
        - Input layer:  2 neurons
        - Hidden layer: 3 neurons (sigmoid activation)
        - Output layer: 1 neuron  (sigmoid activation)

    Parameters:
        - W1: shape ``(2, 3)`` -- input-to-hidden weights
        - b1: shape ``(1, 3)`` -- hidden-layer biases
        - W2: shape ``(3, 1)`` -- hidden-to-output weights
        - b2: shape ``(1, 1)`` -- output-layer bias
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 3,
        output_size: int = 1,
        seed: int = 42,
    ) -> None:
        """Initialize network dimensions and deterministic parameters.

        Args:
            input_size: Number of input features (default: 2).
            hidden_size: Number of hidden neurons (default: 3).
            output_size: Number of output neurons (default: 1).
            seed: Random seed for reproducible initialization.
        """
        if input_size <= 0 or hidden_size <= 0 or output_size <= 0:
            raise ValueError("All layer sizes must be positive integers.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.seed = seed
        self.last_forward: ForwardPass | None = None

        rng = np.random.default_rng(seed)

        # Xavier/Glorot normal scale keeps sigmoid pre-activations well-behaved.
        w1_std = np.sqrt(2.0 / (input_size + hidden_size))
        w2_std = np.sqrt(2.0 / (hidden_size + output_size))

        self.W1: np.ndarray = rng.normal(
            loc=0.0, scale=w1_std, size=(input_size, hidden_size)
        )
        # Small seeded random biases make the bias shift visible in inspection.
        self.b1: np.ndarray = rng.normal(
            loc=0.0, scale=0.1, size=(1, hidden_size)
        )
        self.W2: np.ndarray = rng.normal(
            loc=0.0, scale=w2_std, size=(hidden_size, output_size)
        )
        self.b2: np.ndarray = rng.normal(
            loc=0.0, scale=0.1, size=(1, output_size)
        )

    @property
    def architecture(self) -> tuple[int, int, int]:
        """Return layer sizes as ``(input_size, hidden_size, output_size)``."""
        return (self.input_size, self.hidden_size, self.output_size)

    def get_parameters(self) -> dict[str, np.ndarray]:
        """Return copies of all trainable parameter arrays."""
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
        }

    def _validate_input(self, x: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
        """Validate and normalize input into a 2D float64 array ``(batch, input_size)``."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected a 1D or 2D input array, got {arr.ndim}D with shape {arr.shape}."
            )

        if arr.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {arr.shape[1]}."
            )
        return arr

    def forward(self, x: np.ndarray | list[float] | list[list[float]]) -> ForwardPass:
        """Run one deterministic forward pass and return all intermediate values.

        Equations:
            Z1 = X @ W1 + b1
            A1 = sigmoid(Z1)
            Z2 = A1 @ W2 + b2
            Y_hat = sigmoid(Z2)

        Args:
            x: Input vector of shape ``(input_size,)`` or batch of shape
               ``(batch_size, input_size)``.

        Returns:
            ``ForwardPass`` containing copies of ``X``, ``Z1``, ``A1``, ``Z2``,
            and ``Y_hat``.
        """
        X = self._validate_input(x)

        Z1 = X @ self.W1 + self.b1
        A1 = sigmoid(Z1)
        Z2 = A1 @ self.W2 + self.b2
        Y_hat = sigmoid(Z2)

        result = ForwardPass(
            X=X.copy(),
            Z1=Z1,
            A1=A1,
            Z2=Z2,
            Y_hat=Y_hat,
        )
        self.last_forward = result
        return result

    def predict(self, x: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
        """Compute only the final prediction ``Y_hat``."""
        return self.forward(x).Y_hat

    def get_state(self) -> dict[str, object]:
        """Return a serializable snapshot of network configuration, parameters, and last pass."""
        params = {
            name: {"shape": list(arr.shape), "values": arr.tolist()}
            for name, arr in self.get_parameters().items()
        }
        return {
            "architecture": list(self.architecture),
            "seed": self.seed,
            "activation": "sigmoid",
            "parameters": params,
            "last_forward": (
                self.last_forward.to_serializable()
                if self.last_forward is not None
                else None
            ),
        }
