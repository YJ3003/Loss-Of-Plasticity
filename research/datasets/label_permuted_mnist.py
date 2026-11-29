"""Label-Permuted MNIST continual learning task generator.

Constructs a reproducible ``TaskSequence`` where:
- Normalized MNIST images (``(1, 28, 28)``) are shared without duplication.
- Task 0 uses the original MNIST class-label ordering ``[0, ..., 9]``.
- Tasks 1..(num_tasks - 1) apply fixed, distinct bijective class-label
  permutations ``y' = sigma_t(y)``, testing concept/output-head shift while
  holding spatial image features constant.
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
class LabelPermutedMNISTConfig:
    """Configuration for generating a Label-Permuted MNIST task sequence."""

    num_tasks: int = 10
    seed: int = 42
    data_dir: Path | str = DEFAULT_DATA_DIR
    normalize: bool = True
    download: bool = True
    task_id_prefix: str = "label_permuted_mnist_task"

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_tasks, bool)
            or not isinstance(self.num_tasks, int)
            or self.num_tasks < 1
        ):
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


class LabelPermutedImageDataset(Dataset[Any]):
    """Zero-copy dataset wrapper applying a fixed class-label bijection."""

    def __init__(
        self,
        base_dataset: Dataset[Any],
        label_permutation: torch.Tensor,
    ) -> None:
        if len(base_dataset) == 0:
            raise ValueError("base_dataset must not be empty.")
        if label_permutation.ndim != 1 or label_permutation.numel() < 2:
            raise ValueError(
                "label_permutation must be a 1D tensor with at least 2 classes, "
                f"got shape {tuple(label_permutation.shape)}."
            )

        perm = label_permutation.detach().cpu().to(dtype=torch.int64).clone()
        num_classes = int(perm.numel())
        expected = torch.arange(num_classes, dtype=torch.int64)
        if not torch.equal(torch.sort(perm).values, expected):
            raise ValueError(
                f"label_permutation must be a valid bijection over [0, {num_classes - 1}]."
            )

        self.base_dataset = base_dataset
        self._label_permutation = perm
        self.num_classes = num_classes
        self.is_identity = bool(torch.equal(self._label_permutation, expected))

    @property
    def label_permutation(self) -> torch.Tensor:
        """Return an independent copy of the 1D class-label permutation."""
        return self._label_permutation.clone()

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, label = self.base_dataset[index]
        label_int = int(label)
        if not (0 <= label_int < self.num_classes):
            raise ValueError(
                f"Sample label {label_int} out of bounds [0, {self.num_classes - 1}]."
            )
        if self.is_identity:
            return image, label_int
        mapped = int(self._label_permutation[label_int].item())
        return image, mapped


def _hash_label_permutation(permutation: torch.Tensor) -> str:
    arr = permutation.detach().cpu().to(dtype=torch.int64).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def generate_label_permutation(
    num_classes: int,
    seed: int,
    task_index: int,
    seen_hashes: set[str] | None = None,
) -> tuple[torch.Tensor, str, int]:
    """Generate a reproducible bijection over ``[0, num_classes - 1]``.

    Task 0 always receives the identity mapping ``[0, ..., num_classes - 1]``.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes!r}.")

    identity = torch.arange(num_classes, dtype=torch.int64)
    if task_index == 0:
        digest = _hash_label_permutation(identity)
        return identity, digest, num_classes

    salt = 0
    # Domain tag prevents colliding RNG streams with pixel permutations.
    domain_tag = 710_000
    while True:
        seed_seq = np.random.SeedSequence([domain_tag, int(seed), int(task_index), int(salt)])
        rng = np.random.default_rng(seed_seq)
        perm = torch.from_numpy(rng.permutation(num_classes).astype(np.int64))
        digest = _hash_label_permutation(perm)

        is_identity = bool(torch.equal(perm, identity))
        already_seen = seen_hashes is not None and digest in seen_hashes
        if not is_identity and not already_seen:
            fixed_points = int(torch.sum(perm == identity).item())
            return perm, digest, fixed_points
        salt += 1


def _infer_dataset_shape_and_classes(dataset: Dataset[Any]) -> tuple[tuple[int, ...], int]:
    sample_image, _ = dataset[0]
    if not isinstance(sample_image, torch.Tensor):
        raise TypeError(
            f"Expected dataset to return torch.Tensor images, got {type(sample_image).__name__}."
        )
    image_shape = tuple(int(dim) for dim in sample_image.shape)

    labels_attr = getattr(dataset, "targets", None)
    if labels_attr is None:
        labels_attr = getattr(dataset, "labels", None)
    if labels_attr is not None:
        max_label = int(max(int(v) for v in labels_attr))
        num_classes = max(MNIST_NUM_CLASSES if image_shape == MNIST_IMAGE_SHAPE else 0, max_label + 1)
    else:
        seen_labels = {int(dataset[i][1]) for i in range(len(dataset))}
        num_classes = max(seen_labels) + 1
    return image_shape, num_classes


def create_label_permuted_mnist_tasks_from_datasets(
    train_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    config: LabelPermutedMNISTConfig | None = None,
    *,
    dataset_metadata: dict[str, Any] | None = None,
) -> TaskSequence:
    """Build a Label-Permuted MNIST ``TaskSequence`` from existing train/test datasets."""
    cfg = LabelPermutedMNISTConfig() if config is None else config
    image_shape, num_classes = _infer_dataset_shape_and_classes(train_dataset)
    classes = tuple(range(num_classes))

    seen_hashes: set[str] = set()
    tasks: list[ContinualTask] = []

    for task_index in range(cfg.num_tasks):
        perm, digest, fixed_points = generate_label_permutation(
            num_classes=num_classes,
            seed=cfg.seed,
            task_index=task_index,
            seen_hashes=seen_hashes,
        )
        seen_hashes.add(digest)

        perm_train = LabelPermutedImageDataset(train_dataset, perm)
        perm_test = LabelPermutedImageDataset(test_dataset, perm)

        task_id = f"{cfg.task_id_prefix}_{task_index:02d}"
        description = (
            "Original MNIST class labels (identity mapping)"
            if task_index == 0
            else f"Fixed random class-label permutation #{task_index}"
        )
        tasks.append(
            ContinualTask(
                task_id=task_id,
                task_index=task_index,
                train_dataset=perm_train,
                test_dataset=perm_test,
                classes=classes,
                image_shape=image_shape,
                transform_info={
                    "type": "label_permutation",
                    "is_identity": task_index == 0,
                    "num_classes": num_classes,
                    "fixed_points": fixed_points,
                    "permutation_sha256": digest,
                    "label_permutation": perm.tolist(),
                },
                metadata={
                    "benchmark": "LabelPermutedMNIST",
                    "description": description,
                    "normalization": {
                        "enabled": cfg.normalize,
                        "mean": list(MNIST_MEAN) if cfg.normalize else None,
                        "std": list(MNIST_STD) if cfg.normalize else None,
                    },
                    **(dataset_metadata or {}),
                },
                task_config={
                    "seed": cfg.seed,
                    "normalize": cfg.normalize,
                },
            )
        )

    return TaskSequence(
        tasks=tasks,
        benchmark_name="LabelPermutedMNIST",
        sequence_config={
            "num_tasks": cfg.num_tasks,
            "seed": cfg.seed,
            "normalize": cfg.normalize,
            "task_id_prefix": cfg.task_id_prefix,
        },
        metadata={
            "description": (
                "Label-Permuted MNIST continual learning task sequence sharing "
                "underlying MNIST inputs without pixel copying."
            ),
            **(dataset_metadata or {}),
        },
    )


def build_label_permuted_mnist(
    config: LabelPermutedMNISTConfig | None = None,
    *,
    dataset_cls: type[Dataset[Any]] | None = None,
) -> TaskSequence:
    """Load MNIST via Milestone 6 pipeline and build Label-Permuted MNIST tasks."""
    cfg = LabelPermutedMNISTConfig() if config is None else config
    mnist_cfg = MNISTConfig(
        data_dir=cfg.data_dir,
        download=cfg.download,
        normalize=cfg.normalize,
        seed=cfg.seed,
    )
    bundle = (
        load_mnist(mnist_cfg)
        if dataset_cls is None
        else load_mnist(mnist_cfg, dataset_cls=dataset_cls)
    )
    return create_label_permuted_mnist_tasks_from_datasets(
        train_dataset=bundle.train_dataset,
        test_dataset=bundle.test_dataset,
        config=cfg,
        dataset_metadata={"data_dir": str(mnist_cfg.resolved_data_dir)},
    )


def create_label_permuted_mnist_probe_task_from_datasets(
    train_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    *,
    probe_seed: int = 20042,
    excluded_hashes: set[str] | None = None,
    normalize: bool = True,
    task_id: str = "label_permuted_mnist_probe",
    dataset_metadata: dict[str, Any] | None = None,
) -> ContinualTask:
    """Create a dedicated unseen Label-Permuted MNIST probe task distinct from history."""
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

    image_shape, num_classes = _infer_dataset_shape_and_classes(train_dataset)
    classes = tuple(range(num_classes))

    perm, digest, fixed_points = generate_label_permutation(
        num_classes=num_classes,
        seed=probe_seed,
        task_index=1,
        seen_hashes=excluded_hashes,
    )

    perm_train = LabelPermutedImageDataset(train_dataset, perm)
    perm_test = LabelPermutedImageDataset(test_dataset, perm)

    return ContinualTask(
        task_id=task_id,
        task_index=0,
        train_dataset=perm_train,
        test_dataset=perm_test,
        classes=classes,
        image_shape=image_shape,
        transform_info={
            "type": "label_permutation",
            "is_identity": False,
            "is_probe_task": True,
            "num_classes": num_classes,
            "fixed_points": fixed_points,
            "probe_seed": int(probe_seed),
            "permutation_sha256": digest,
            "distinct_from_excluded": True,
            "label_permutation": perm.tolist(),
        },
        metadata={
            "benchmark": "LabelPermutedMNIST_Probe",
            "description": f"Dedicated fixed label-permutation probe (seed={probe_seed})",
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


def build_label_permuted_mnist_probe_task(
    history_sequence: TaskSequence,
    *,
    probe_seed: int = 20042,
    task_id: str = "label_permuted_mnist_probe",
) -> ContinualTask:
    """Build a fixed Label-Permuted MNIST probe task sharing ``history_sequence`` base data."""
    first_task = history_sequence[0]
    if not hasattr(first_task.train_dataset, "base_dataset") or not hasattr(
        first_task.test_dataset, "base_dataset"
    ):
        raise TypeError("history_sequence tasks must wrap shared base_dataset objects.")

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

    return create_label_permuted_mnist_probe_task_from_datasets(
        train_dataset=base_train,
        test_dataset=base_test,
        probe_seed=probe_seed,
        excluded_hashes=history_hashes,
        normalize=normalize,
        task_id=task_id,
        dataset_metadata=extra_meta,
    )
