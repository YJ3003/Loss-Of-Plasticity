"""Reusable MNIST dataset and DataLoader pipeline built with torchvision.

Uses the standard MNIST 60,000-image training split and 10,000-image test split.
Images are converted to float32 tensors of shape ``(1, 28, 28)`` in ``[0, 1]``
and optionally normalized with the standard MNIST channel statistics
``mean = (0.1307,)`` and ``std = (0.3081,)``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from research.reproducibility import make_torch_generator, seed_worker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

MNIST_MEAN: tuple[float, ...] = (0.1307,)
MNIST_STD: tuple[float, ...] = (0.3081,)
MNIST_IMAGE_SHAPE: tuple[int, int, int] = (1, 28, 28)
MNIST_NUM_CLASSES: int = 10


@dataclass(frozen=True)
class MNISTConfig:
    """Configuration for MNIST dataset loading and DataLoader creation.

    Attributes:
        data_dir: Local directory where torchvision stores MNIST files.
        batch_size: Mini-batch size for the training DataLoader.
        test_batch_size: Mini-batch size for the test DataLoader (defaults to
            ``batch_size`` when ``None``).
        shuffle_train: Whether to shuffle training examples each epoch.
        shuffle_test: Whether to shuffle test examples (default ``False``).
        download: Download MNIST automatically if missing in ``data_dir``.
        num_workers: Number of DataLoader worker processes (default ``0``).
        pin_memory: Pin host memory for CUDA transfers (default ``False``).
        normalize: Apply ``Normalize((0.1307,), (0.3081,))`` after ``ToTensor()``.
        seed: Optional seed for reproducible training DataLoader shuffling.
    """

    data_dir: Path | str = DEFAULT_DATA_DIR
    batch_size: int = 64
    test_batch_size: int | None = None
    shuffle_train: bool = True
    shuffle_test: bool = False
    download: bool = True
    num_workers: int = 0
    pin_memory: bool = False
    normalize: bool = True
    seed: int | None = 42

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.test_batch_size is not None and (
            isinstance(self.test_batch_size, bool) or self.test_batch_size < 1
        ):
            raise ValueError(
                f"test_batch_size must be >= 1 when set, got {self.test_batch_size}."
            )
        if isinstance(self.num_workers, bool) or self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")

    @property
    def resolved_data_dir(self) -> Path:
        """Return ``data_dir`` as a resolved ``Path`` object."""
        return Path(self.data_dir)

    @property
    def resolved_test_batch_size(self) -> int:
        """Return effective batch size for the test DataLoader."""
        return self.batch_size if self.test_batch_size is None else self.test_batch_size


@dataclass(frozen=True)
class MNISTDataBundle:
    """Container exposing MNIST datasets, DataLoaders, and pipeline metadata."""

    config: MNISTConfig
    train_dataset: Dataset[Any]
    test_dataset: Dataset[Any]
    train_loader: DataLoader[Any]
    test_loader: DataLoader[Any]
    num_classes: int = MNIST_NUM_CLASSES
    image_shape: tuple[int, int, int] = MNIST_IMAGE_SHAPE
    mean: tuple[float, ...] = MNIST_MEAN
    std: tuple[float, ...] = MNIST_STD


def build_mnist_transform(normalize: bool = True) -> transforms.Compose:
    """Build the image transform pipeline for MNIST.

    Steps:
        1. ``transforms.ToTensor()`` converts ``(28, 28)`` uint8 images in
           ``[0, 255]`` to float32 tensors of shape ``(1, 28, 28)`` in ``[0.0, 1.0]``.
        2. When ``normalize=True``, ``transforms.Normalize((0.1307,), (0.3081,))``
           standardizes pixels to ``(x - 0.1307) / 0.3081`` (approximate range
           ``[-0.4242, 2.8215]``).
    """
    steps: list[Any] = [transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize(MNIST_MEAN, MNIST_STD))
    return transforms.Compose(steps)


def create_mnist_dataloaders(
    train_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    config: MNISTConfig,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Wrap existing train and test datasets in configured DataLoaders."""
    train_generator = (
        make_torch_generator(config.seed)
        if config.shuffle_train and config.seed is not None
        else None
    )
    test_generator = (
        make_torch_generator(config.seed)
        if config.shuffle_test and config.seed is not None
        else None
    )

    worker_init = seed_worker if config.num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=config.shuffle_train,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        generator=train_generator,
        worker_init_fn=worker_init,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.resolved_test_batch_size,
        shuffle=config.shuffle_test,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        generator=test_generator,
        worker_init_fn=worker_init,
    )
    return train_loader, test_loader


def load_mnist(
    config: MNISTConfig | None = None,
    *,
    dataset_cls: type[Dataset[Any]] = datasets.MNIST,
) -> MNISTDataBundle:
    """Load the conventional MNIST train/test splits and build DataLoaders.

    Args:
        config: ``MNISTConfig`` controlling directory, batch size, shuffling,
            normalization, download behavior, and seeding. Defaults to ``MNISTConfig()``.
        dataset_cls: Dataset constructor matching ``torchvision.datasets.MNIST``
            (can be overridden in tests to avoid downloading).

    Returns:
        ``MNISTDataBundle`` exposing datasets, DataLoaders, and metadata.
    """
    cfg = MNISTConfig() if config is None else config
    data_dir = cfg.resolved_data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    transform = build_mnist_transform(normalize=cfg.normalize)

    train_dataset = dataset_cls(
        root=str(data_dir),
        train=True,
        transform=transform,
        download=cfg.download,
    )
    test_dataset = dataset_cls(
        root=str(data_dir),
        train=False,
        transform=transform,
        download=cfg.download,
    )

    train_loader, test_loader = create_mnist_dataloaders(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=cfg,
    )

    return MNISTDataBundle(
        config=cfg,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        test_loader=test_loader,
    )
