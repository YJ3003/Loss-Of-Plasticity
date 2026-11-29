"""Permuted MNIST continual learning task generator.

Constructs a reproducible ``TaskSequence`` where:
- Task 0 uses the original MNIST pixel ordering (identity permutation).
- Tasks 1..(num_tasks - 1) apply fixed, distinct random pixel permutations.
- Train and test splits for each task share the exact same permutation and
  reference the underlying base datasets without duplicating image storage.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from research.datasets.mnist import (
    DEFAULT_DATA_DIR,
    MNIST_IMAGE_SHAPE,
    MNIST_MEAN,
    MNIST_NUM_CLASSES,
    MNIST_STD,
    MNISTConfig,
    load_mnist,
)
from research.datasets.tasks import ContinualTask, TaskSequence
from research.reproducibility import MAX_SEED


@dataclass(frozen=True)
class PermutedMNISTConfig:
    """Configuration for generating a Permuted MNIST task sequence."""

    num_tasks: int = 5
    seed: int = 42
    data_dir: Path | str = DEFAULT_DATA_DIR
    normalize: bool = True
    download: bool = True
    task_id_prefix: str = "permuted_mnist_task"

    def __post_init__(self) -> None:
        if isinstance(self.num_tasks, bool) or not isinstance(self.num_tasks, int) or self.num_tasks < 1:
            raise ValueError(f"num_tasks must be >= 1, got {self.num_tasks!r}.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not (0 <= self.seed <= MAX_SEED)
        ):
            raise ValueError(
                f"seed must be an integer in [0, {MAX_SEED}], got {self.seed!r}."
            )
        if not isinstance(self.task_id_prefix, str) or not self.task_id_prefix.strip():
            raise ValueError("task_id_prefix must be a non-empty string.")


class PermutedImageDataset(Dataset[Any]):
    """Zero-copy dataset wrapper applying a fixed 1D pixel-index permutation."""

    def __init__(self, base_dataset: Dataset[Any], permutation: torch.Tensor) -> None:
        if len(base_dataset) == 0:
            raise ValueError("base_dataset must not be empty.")
        if permutation.ndim != 1 or permutation.numel() == 0:
            raise ValueError(
                f"permutation must be a non-empty 1D tensor, got shape {tuple(permutation.shape)}."
            )

        perm = permutation.detach().cpu().to(dtype=torch.int64).clone()
        num_pixels = int(perm.numel())
        expected = torch.arange(num_pixels, dtype=torch.int64)
        if not torch.equal(torch.sort(perm).values, expected):
            raise ValueError("permutation must be a valid bijection over [0, num_pixels - 1].")

        sample_image, _ = base_dataset[0]
        if not isinstance(sample_image, torch.Tensor):
            raise TypeError(
                f"Expected base_dataset to return torch.Tensor images, got {type(sample_image).__name__}."
            )
        if sample_image.numel() != num_pixels:
            raise ValueError(
                f"permutation length {num_pixels} does not match image pixel count {sample_image.numel()}."
            )

        self.base_dataset = base_dataset
        self._permutation = perm
        self.num_pixels = num_pixels
        self.is_identity = bool(torch.equal(self._permutation, expected))

    @property
    def permutation(self) -> torch.Tensor:
        """Return an independent copy of the 1D pixel-index permutation."""
        return self._permutation.clone()

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Any]:
        image, label = self.base_dataset[index]
        if self.is_identity:
            return image, label
        orig_shape = image.shape
        permuted = image.reshape(-1)[self._permutation].reshape(orig_shape)
        return permuted, label


def _hash_permutation(permutation: torch.Tensor) -> str:
    """Compute a deterministic SHA-256 hex digest of an int64 permutation tensor."""
    arr = permutation.detach().cpu().to(dtype=torch.int64).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def generate_task_permutation(
    num_pixels: int,
    seed: int,
    task_index: int,
    seen_hashes: set[str] | None = None,
) -> tuple[torch.Tensor, str, int]:
    """Generate a reproducible pixel-index permutation for ``task_index``.

    Task 0 always receives the identity permutation ``[0, ..., num_pixels - 1]``.
    Subsequent tasks derive an independent stream via ``np.random.SeedSequence``
    keyed by ``(seed, task_index)``, bumping a deterministic salt only if a
    collision with ``seen_hashes`` ever occurs.

    Returns:
        ``(permutation_tensor, sha256_digest, fixed_point_count)``
    """
    if num_pixels < 2 and task_index > 0:
        raise ValueError("Cannot generate distinct non-identity permutation for < 2 pixels.")

    if task_index == 0:
        perm = torch.arange(num_pixels, dtype=torch.int64)
        digest = _hash_permutation(perm)
        return perm, digest, num_pixels

    salt = 0
    while True:
        seed_seq = np.random.SeedSequence([int(seed), int(task_index), int(salt)])
        rng = np.random.default_rng(seed_seq)
        perm_np = rng.permutation(num_pixels).astype(np.int64)
        perm = torch.from_numpy(perm_np)
        digest = _hash_permutation(perm)

        is_identity = bool(torch.equal(perm, torch.arange(num_pixels, dtype=torch.int64)))
        already_seen = seen_hashes is not None and digest in seen_hashes
        if not is_identity and not already_seen:
            fixed_points = int(torch.sum(perm == torch.arange(num_pixels, dtype=torch.int64)).item())
            return perm, digest, fixed_points
        salt += 1


def create_permuted_mnist_tasks_from_datasets(
    train_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    config: PermutedMNISTConfig | None = None,
    *,
    dataset_metadata: dict[str, Any] | None = None,
) -> TaskSequence:
    """Build a Permuted MNIST ``TaskSequence`` from existing train/test datasets.

    Shares ``train_dataset`` and ``test_dataset`` across all tasks via
    ``PermutedImageDataset`` without duplicating pixel data in memory.
    """
    cfg = PermutedMNISTConfig() if config is None else config
    sample_image, _ = train_dataset[0]
    image_shape = tuple(int(dim) for dim in sample_image.shape)
    num_pixels = int(sample_image.numel())
    classes = tuple(range(MNIST_NUM_CLASSES))

    seen_hashes: set[str] = set()
    tasks: list[ContinualTask] = []

    for task_idx in range(cfg.num_tasks):
        perm, digest, fixed_points = generate_task_permutation(
            num_pixels=num_pixels,
            seed=cfg.seed,
            task_index=task_idx,
            seen_hashes=seen_hashes,
        )
        seen_hashes.add(digest)

        task_id = f"{cfg.task_id_prefix}_{task_idx:02d}"
        permuted_train = PermutedImageDataset(train_dataset, perm)
        permuted_test = PermutedImageDataset(test_dataset, perm)

        is_identity = task_idx == 0
        transform_info: dict[str, Any] = {
            "type": "pixel_permutation",
            "is_identity": is_identity,
            "num_pixels": num_pixels,
            "fixed_points": fixed_points,
            "permutation_sha256": digest,
            "permutation": perm.tolist(),
        }
        task_meta = {
            "benchmark": "PermutedMNIST",
            "description": (
                "Original MNIST pixel ordering"
                if is_identity
                else f"Fixed random pixel permutation (task {task_idx})"
            ),
            "normalization": {
                "enabled": cfg.normalize,
                "mean": list(MNIST_MEAN) if cfg.normalize else None,
                "std": list(MNIST_STD) if cfg.normalize else None,
            },
            **(dataset_metadata or {}),
        }
        task_cfg = {
            "seed": cfg.seed,
            "task_index": task_idx,
            "normalize": cfg.normalize,
        }

        tasks.append(
            ContinualTask(
                task_id=task_id,
                task_index=task_idx,
                train_dataset=permuted_train,
                test_dataset=permuted_test,
                classes=classes,
                image_shape=image_shape,
                transform_info=transform_info,
                metadata=task_meta,
                task_config=task_cfg,
            )
        )

    return TaskSequence(
        tasks=tasks,
        benchmark_name="PermutedMNIST",
        sequence_config={
            "num_tasks": cfg.num_tasks,
            "seed": cfg.seed,
            "normalize": cfg.normalize,
            "data_dir": str(cfg.data_dir),
            "task_id_prefix": cfg.task_id_prefix,
        },
        metadata={
            "num_classes": MNIST_NUM_CLASSES,
            "image_shape": list(MNIST_IMAGE_SHAPE),
            "shared_base_datasets": True,
        },
    )


def build_permuted_mnist(
    config: PermutedMNISTConfig | None = None,
    *,
    dataset_cls: type[Dataset[Any]] | None = None,
) -> TaskSequence:
    """Load MNIST once via Milestone 6's pipeline and build Permuted MNIST tasks."""
    cfg = PermutedMNISTConfig() if config is None else config
    mnist_cfg = MNISTConfig(
        data_dir=cfg.data_dir,
        download=cfg.download,
        normalize=cfg.normalize,
        seed=cfg.seed,
    )
    if dataset_cls is None:
        bundle = load_mnist(mnist_cfg)
    else:
        bundle = load_mnist(mnist_cfg, dataset_cls=dataset_cls)

    return create_permuted_mnist_tasks_from_datasets(
        train_dataset=bundle.train_dataset,
        test_dataset=bundle.test_dataset,
        config=cfg,
        dataset_metadata={"data_dir": str(mnist_cfg.resolved_data_dir)},
    )


def create_permuted_mnist_probe_task_from_datasets(
    train_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    *,
    probe_seed: int = 10042,
    excluded_hashes: set[str] | None = None,
    normalize: bool = True,
    task_id: str = "permuted_mnist_probe",
    dataset_metadata: dict[str, Any] | None = None,
) -> ContinualTask:
    """Create a dedicated, fixed Permuted MNIST probe task distinct from history tasks."""
    if (
        isinstance(probe_seed, bool)
        or not isinstance(probe_seed, int)
        or not (0 <= probe_seed <= MAX_SEED)
    ):
        raise ValueError(
            f"probe_seed must be an integer in [0, {MAX_SEED}], got {probe_seed!r}."
        )
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string.")

    sample_image, _ = train_dataset[0]
    image_shape = tuple(int(dim) for dim in sample_image.shape)
    num_pixels = int(sample_image.numel())
    classes = tuple(range(MNIST_NUM_CLASSES))

    perm, digest, fixed_points = generate_task_permutation(
        num_pixels=num_pixels,
        seed=probe_seed,
        task_index=1,
        seen_hashes=excluded_hashes,
    )

    permuted_train = PermutedImageDataset(train_dataset, perm)
    permuted_test = PermutedImageDataset(test_dataset, perm)

    return ContinualTask(
        task_id=task_id,
        task_index=0,
        train_dataset=permuted_train,
        test_dataset=permuted_test,
        classes=classes,
        image_shape=image_shape,
        transform_info={
            "type": "pixel_permutation",
            "is_identity": False,
            "is_probe_task": True,
            "num_pixels": num_pixels,
            "fixed_points": fixed_points,
            "probe_seed": int(probe_seed),
            "permutation_sha256": digest,
            "distinct_from_excluded": True,
            "permutation": perm.tolist(),
        },
        metadata={
            "benchmark": "PermutedMNIST_Probe",
            "description": f"Dedicated fixed probe permutation (seed={probe_seed})",
            "normalization": {
                "enabled": normalize,
                "mean": list(MNIST_MEAN) if normalize else None,
                "std": list(MNIST_STD) if normalize else None,
            },
            **(dataset_metadata or {}),
        },
        task_config={
            "probe_seed": int(probe_seed),
            "normalize": normalize,
        },
    )


def build_permuted_mnist_probe_task(
    history_sequence: TaskSequence,
    *,
    probe_seed: int = 10042,
    task_id: str = "permuted_mnist_probe",
) -> ContinualTask:
    """Build a fixed Permuted MNIST probe task sharing ``history_sequence`` base data."""
    first_task = history_sequence[0]
    if not hasattr(first_task.train_dataset, "base_dataset") or not hasattr(
        first_task.test_dataset, "base_dataset"
    ):
        raise TypeError(
            "history_sequence tasks must wrap shared base_dataset objects."
        )

    base_train = first_task.train_dataset.base_dataset
    base_test = first_task.test_dataset.base_dataset
    history_hashes = {
        str(task.transform_info["permutation_sha256"])
        for task in history_sequence
        if "permutation_sha256" in task.transform_info
    }
    normalize = bool(first_task.task_config.get("normalize", True))
    data_dir = first_task.metadata.get("data_dir")
    extra_meta = {"data_dir": data_dir} if data_dir is not None else None

    return create_permuted_mnist_probe_task_from_datasets(
        train_dataset=base_train,
        test_dataset=base_test,
        probe_seed=probe_seed,
        excluded_hashes=history_hashes,
        normalize=normalize,
        task_id=task_id,
        dataset_metadata=extra_meta,
    )
