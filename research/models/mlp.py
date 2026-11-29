"""Configurable PyTorch MLP baseline model for image classification."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class MLPConfig:
    """Configuration describing a 1-hidden-layer ReLU MLP."""

    input_dim: int = 784
    hidden_dim: int = 256
    output_dim: int = 10

    def __post_init__(self) -> None:
        for name, value in (
            ("input_dim", self.input_dim),
            ("hidden_dim", self.hidden_dim),
            ("output_dim", self.output_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")


class BaselineMLP(nn.Module):
    """Single-hidden-layer ReLU Multi-Layer Perceptron returning raw logits.

    Default Architecture (MNIST):
        Input ``(B, 1, 28, 28)`` -> Flatten ``(B, 784)``
        -> Linear(784, 256) -> ReLU
        -> Linear(256, 10)  -> Logits ``(B, 10)``
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 256,
        output_dim: int = 10,
    ) -> None:
        super().__init__()
        self.config = MLPConfig(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )
        self.input_dim = self.config.input_dim
        self.hidden_dim = self.config.hidden_dim
        self.output_dim = self.config.output_dim

        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits from image or flattened input tensors."""
        if x.ndim < 2:
            raise ValueError(
                f"Expected at least a 2D batch tensor (B, ...), got shape {tuple(x.shape)}."
            )
        flat = self.flatten(x)
        if flat.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected flattened input width {self.input_dim}, got {flat.shape[1]}."
            )
        hidden = self.activation(self.fc1(flat))
        return self.fc2(hidden)

    def get_config(self) -> dict[str, int]:
        """Return JSON- and checkpoint-friendly architecture dimensions."""
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        }

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of parameters in the model."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
