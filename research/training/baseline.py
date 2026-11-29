"""Reusable supervised training and evaluation pipeline for BaselineMLP.

Designed for conventional single-task supervised baselines using
``nn.CrossEntropyLoss`` and ``torch.optim.SGD``. Synchronizes asynchronous
GPU/MPS devices around epoch training and evaluation blocks for accurate timing.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from research.models.mlp import BaselineMLP
from research.reproducibility import resolve_device, synchronize_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


@dataclass(frozen=True)
class BaselineTrainingConfig:
    """Configuration for supervised PyTorch baseline training."""

    learning_rate: float = 0.05
    epochs: int = 5
    batch_size: int = 64
    test_batch_size: int | None = 256
    hidden_dim: int = 256
    seed: int = 42
    deterministic: bool = True
    device: str = "auto"
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR

    def __post_init__(self) -> None:
        if (
            isinstance(self.learning_rate, bool)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0.0
        ):
            raise ValueError(
                f"learning_rate must be a finite positive float, got {self.learning_rate!r}."
            )
        for name, value in (
            ("epochs", self.epochs),
            ("batch_size", self.batch_size),
            ("hidden_dim", self.hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.test_batch_size is not None and (
            isinstance(self.test_batch_size, bool)
            or not isinstance(self.test_batch_size, int)
            or self.test_batch_size < 1
        ):
            raise ValueError(
                f"test_batch_size must be a positive integer when set, got {self.test_batch_size!r}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}.")

    def to_serializable(self) -> dict[str, Any]:
        """Return plain built-in dict safe for ``torch.save`` / ``weights_only=True``."""
        return {
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "test_batch_size": (
                None if self.test_batch_size is None else int(self.test_batch_size)
            ),
            "hidden_dim": int(self.hidden_dim),
            "seed": int(self.seed),
            "deterministic": bool(self.deterministic),
            "device": str(self.device),
            "checkpoint_dir": str(self.checkpoint_dir),
        }


@dataclass(frozen=True)
class EpochResult:
    """Metrics and synchronized timings recorded for one completed epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    test_loss: float
    test_accuracy: float
    train_duration_sec: float
    eval_duration_sec: float
    train_samples: int
    test_samples: int

    @property
    def train_samples_per_sec(self) -> float:
        """Training throughput in samples/sec, strictly excluding evaluation."""
        if self.train_duration_sec <= 0.0:
            return 0.0
        return float(self.train_samples) / self.train_duration_sec

    def to_serializable(self) -> dict[str, float | int]:
        """Return plain built-in dict for serialization."""
        return {
            "epoch": int(self.epoch),
            "train_loss": float(self.train_loss),
            "train_accuracy": float(self.train_accuracy),
            "test_loss": float(self.test_loss),
            "test_accuracy": float(self.test_accuracy),
            "train_duration_sec": float(self.train_duration_sec),
            "eval_duration_sec": float(self.eval_duration_sec),
            "train_samples": int(self.train_samples),
            "test_samples": int(self.test_samples),
            "train_samples_per_sec": float(self.train_samples_per_sec),
        }


@dataclass(frozen=True)
class TrainingSummary:
    """Complete summary of initial baseline, per-epoch progress, and timings."""

    device: str
    seed: int
    initial_train_loss: float
    initial_train_accuracy: float
    initial_test_loss: float
    initial_test_accuracy: float
    final_train_loss: float
    final_train_accuracy: float
    final_test_loss: float
    final_test_accuracy: float
    initial_eval_time_sec: float
    total_train_time_sec: float
    total_eval_time_sec: float
    total_elapsed_time_sec: float
    mean_train_samples_per_sec: float
    epochs: tuple[EpochResult, ...]

    def to_serializable(self) -> dict[str, Any]:
        """Return plain built-in dict for checkpoints and JSON logs."""
        return {
            "device": str(self.device),
            "seed": int(self.seed),
            "initial_train_loss": float(self.initial_train_loss),
            "initial_train_accuracy": float(self.initial_train_accuracy),
            "initial_test_loss": float(self.initial_test_loss),
            "initial_test_accuracy": float(self.initial_test_accuracy),
            "final_train_loss": float(self.final_train_loss),
            "final_train_accuracy": float(self.final_train_accuracy),
            "final_test_loss": float(self.final_test_loss),
            "final_test_accuracy": float(self.final_test_accuracy),
            "initial_eval_time_sec": float(self.initial_eval_time_sec),
            "total_train_time_sec": float(self.total_train_time_sec),
            "total_eval_time_sec": float(self.total_eval_time_sec),
            "total_elapsed_time_sec": float(self.total_elapsed_time_sec),
            "mean_train_samples_per_sec": float(self.mean_train_samples_per_sec),
            "epochs": [rec.to_serializable() for rec in self.epochs],
        }


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float, int]:
    """Run one full training epoch and return ``(loss, accuracy, duration_sec, samples)``.

    Note:
        Training loss and accuracy are accumulated online across all mini-batches
        as parameters update during the epoch (using detached scalars/predictions
        so no autograd graphs are retained).
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    synchronize_device(device)
    start_time = time.perf_counter()

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        batch_size = int(labels.size(0))

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach().item()) * batch_size
        preds = logits.detach().argmax(dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size

    synchronize_device(device)
    duration_sec = time.perf_counter() - start_time

    if total_samples == 0:
        raise ValueError("train_loader produced 0 samples.")

    return (
        total_loss / total_samples,
        float(total_correct) / total_samples,
        duration_sec,
        total_samples,
    )


SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("sgd", "adam")


def validate_optimizer_name(optimizer_name: str) -> str:
    """Validate and normalize a supported optimizer name."""
    if not isinstance(optimizer_name, str):
        raise ValueError(
            f"optimizer_name must be one of {SUPPORTED_OPTIMIZERS}, got {optimizer_name!r}."
        )
    normalized = optimizer_name.strip().lower()
    if normalized not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer_name={optimizer_name!r}; expected one of {SUPPORTED_OPTIMIZERS}."
        )
    return normalized


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = "sgd",
    learning_rate: float = 0.05,
) -> torch.optim.Optimizer:
    """Instantiate a supported PyTorch optimizer with deterministic config."""
    name = validate_optimizer_name(optimizer_name)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate)
    return torch.optim.Adam(model.parameters(), lr=learning_rate)


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, int]:
    """Evaluate ``model`` in ``eval()`` + ``no_grad()`` mode without updating weights."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    synchronize_device(device)
    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            batch_size = int(labels.size(0))

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

    synchronize_device(device)
    duration_sec = time.perf_counter() - start_time

    if total_samples == 0:
        raise ValueError("data_loader produced 0 samples.")

    return (
        total_loss / total_samples,
        float(total_correct) / total_samples,
        duration_sec,
        total_samples,
    )


def train_baseline(
    model: nn.Module,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    config: BaselineTrainingConfig,
) -> TrainingSummary:
    """Train ``model`` with SGD + CrossEntropyLoss and collect synchronized metrics."""
    device = resolve_device(config.device)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)

    overall_start = time.perf_counter()

    # Record initial pre-training metrics without modifying weights.
    init_train_loss, init_train_acc, init_train_eval_sec, _ = evaluate_model(
        model, train_loader, criterion, device
    )
    init_test_loss, init_test_acc, init_test_eval_sec, _ = evaluate_model(
        model, test_loader, criterion, device
    )
    initial_eval_time_sec = init_train_eval_sec + init_test_eval_sec

    epoch_results: list[EpochResult] = []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc, train_sec, train_samples = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc, eval_sec, test_samples = evaluate_model(
            model, test_loader, criterion, device
        )
        epoch_results.append(
            EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_acc,
                test_loss=test_loss,
                test_accuracy=test_acc,
                train_duration_sec=train_sec,
                eval_duration_sec=eval_sec,
                train_samples=train_samples,
                test_samples=test_samples,
            )
        )

    total_elapsed_time_sec = time.perf_counter() - overall_start
    total_train_time_sec = sum(r.train_duration_sec for r in epoch_results)
    total_eval_time_sec = initial_eval_time_sec + sum(
        r.eval_duration_sec for r in epoch_results
    )
    total_train_samples = sum(r.train_samples for r in epoch_results)
    mean_train_samples_per_sec = (
        float(total_train_samples) / total_train_time_sec
        if total_train_time_sec > 0.0
        else 0.0
    )

    final_epoch = epoch_results[-1]
    return TrainingSummary(
        device=str(device),
        seed=config.seed,
        initial_train_loss=init_train_loss,
        initial_train_accuracy=init_train_acc,
        initial_test_loss=init_test_loss,
        initial_test_accuracy=init_test_acc,
        final_train_loss=final_epoch.train_loss,
        final_train_accuracy=final_epoch.train_accuracy,
        final_test_loss=final_epoch.test_loss,
        final_test_accuracy=final_epoch.test_accuracy,
        initial_eval_time_sec=initial_eval_time_sec,
        total_train_time_sec=total_train_time_sec,
        total_eval_time_sec=total_eval_time_sec,
        total_elapsed_time_sec=total_elapsed_time_sec,
        mean_train_samples_per_sec=mean_train_samples_per_sec,
        epochs=tuple(epoch_results),
    )


def save_checkpoint(
    checkpoint_path: Path | str,
    model: BaselineMLP,
    training_config: BaselineTrainingConfig,
    summary: TrainingSummary,
) -> Path:
    """Persist model weights, architecture config, training config, metrics, and seed."""
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Store CPU tensors and built-in Python types so torch.load(..., weights_only=True) works.
    cpu_state_dict = {
        key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
    }
    payload = {
        "model_state_dict": cpu_state_dict,
        "model_config": model.get_config(),
        "training_config": training_config.to_serializable(),
        "final_metrics": summary.to_serializable(),
        "seed": int(training_config.seed),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    checkpoint_path: Path | str,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a saved checkpoint dictionary safely with ``weights_only=True``."""
    return torch.load(
        Path(checkpoint_path),
        map_location=map_location,
        weights_only=True,
    )


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[BaselineMLP, dict[str, Any]]:
    """Reconstruct ``BaselineMLP`` from a saved checkpoint and move it to ``device``."""
    resolved = resolve_device(device)
    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    model = BaselineMLP(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    model = model.to(resolved)
    model.eval()
    return model, payload
