"""Generic continual learning task and task-sequence abstractions.

Provides benchmark-agnostic containers (``ContinualTask`` and ``TaskSequence``)
designed to support Permuted MNIST today and future benchmarks such as Split
MNIST without altering core task interfaces.
"""

from dataclasses import dataclass, field
from typing import Any, Iterator, overload

import torch
from torch.utils.data import DataLoader, Dataset

from research.reproducibility import make_torch_generator, seed_worker


@dataclass(frozen=True)
class ContinualTask:
    """Represents a single supervised learning task in a continual sequence.

    Attributes:
        task_id: Unique string identifier for this task.
        task_index: Zero-based sequential position in a task stream.
        train_dataset: PyTorch ``Dataset`` for training on this task.
        test_dataset: PyTorch ``Dataset`` for evaluating on this task.
        classes: Tuple of integer class labels associated with this task.
        image_shape: Expected per-sample tensor shape (e.g. ``(1, 28, 28)``).
        transform_info: Serializable description of any task transformation.
        metadata: Descriptive metadata (benchmark name, split sizes, notes).
        task_config: Serializable configuration used to build this task.
    """

    task_id: str
    task_index: int
    train_dataset: Dataset[Any]
    test_dataset: Dataset[Any]
    classes: tuple[int, ...]
    image_shape: tuple[int, ...]
    transform_info: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    task_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError(f"task_id must be a non-empty string, got {self.task_id!r}.")
        if isinstance(self.task_index, bool) or not isinstance(self.task_index, int) or self.task_index < 0:
            raise ValueError(
                f"task_index must be a non-negative integer, got {self.task_index!r}."
            )
        if len(self.train_dataset) == 0:
            raise ValueError(f"Task {self.task_id!r} train_dataset must not be empty.")
        if len(self.test_dataset) == 0:
            raise ValueError(f"Task {self.task_id!r} test_dataset must not be empty.")
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError(
                f"Task {self.task_id!r} classes must be a non-empty tuple of unique labels, "
                f"got {self.classes!r}."
            )
        if not self.image_shape or any(dim <= 0 for dim in self.image_shape):
            raise ValueError(
                f"Task {self.task_id!r} image_shape must have positive dimensions, "
                f"got {self.image_shape!r}."
            )

    @property
    def num_classes(self) -> int:
        """Number of target classes in this task."""
        return len(self.classes)

    @property
    def train_size(self) -> int:
        """Number of examples in ``train_dataset``."""
        return len(self.train_dataset)

    @property
    def test_size(self) -> int:
        """Number of examples in ``test_dataset``."""
        return len(self.test_dataset)

    def make_dataloaders(
        self,
        batch_size: int = 64,
        test_batch_size: int | None = None,
        shuffle_train: bool = True,
        shuffle_test: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        seed: int | None = None,
    ) -> tuple[DataLoader[Any], DataLoader[Any]]:
        """Create train and test DataLoaders for this task without copying data."""
        if isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}.")
        eff_test_batch = batch_size if test_batch_size is None else test_batch_size
        if isinstance(eff_test_batch, bool) or eff_test_batch < 1:
            raise ValueError(f"test_batch_size must be >= 1, got {eff_test_batch!r}.")

        train_gen = (
            make_torch_generator(seed)
            if shuffle_train and seed is not None
            else None
        )
        test_gen = (
            make_torch_generator(seed)
            if shuffle_test and seed is not None
            else None
        )
        worker_init = seed_worker if num_workers > 0 else None

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=train_gen,
            worker_init_fn=worker_init,
        )
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=eff_test_batch,
            shuffle=shuffle_test,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=test_gen,
            worker_init_fn=worker_init,
        )
        return train_loader, test_loader

    def to_metadata_dict(self, include_full_transform: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable summary of this task."""
        transform_payload = dict(self.transform_info)
        if not include_full_transform and "permutation" in transform_payload:
            transform_payload = {
                k: v for k, v in transform_payload.items() if k != "permutation"
            }
        return {
            "task_id": self.task_id,
            "task_index": self.task_index,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "classes": list(self.classes),
            "num_classes": self.num_classes,
            "image_shape": list(self.image_shape),
            "transform_info": transform_payload,
            "metadata": dict(self.metadata),
            "task_config": dict(self.task_config),
        }


class TaskSequence:
    """Ordered, validated sequence of ``ContinualTask`` objects."""

    def __init__(
        self,
        tasks: list[ContinualTask] | tuple[ContinualTask, ...],
        benchmark_name: str,
        sequence_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        require_consistent_image_shape: bool = True,
    ) -> None:
        if not tasks:
            raise ValueError("TaskSequence must contain at least one task.")
        if not isinstance(benchmark_name, str) or not benchmark_name.strip():
            raise ValueError("benchmark_name must be a non-empty string.")

        task_tuple = tuple(tasks)
        by_id: dict[str, ContinualTask] = {}
        expected_shape = task_tuple[0].image_shape

        for expected_idx, task in enumerate(task_tuple):
            if not isinstance(task, ContinualTask):
                raise TypeError(
                    f"Expected ContinualTask elements, got {type(task).__name__}."
                )
            if task.task_index != expected_idx:
                raise ValueError(
                    f"Task {task.task_id!r} has task_index={task.task_index}, "
                    f"expected sequential index {expected_idx}."
                )
            if task.task_id in by_id:
                raise ValueError(f"Duplicate task_id in sequence: {task.task_id!r}.")
            if require_consistent_image_shape and task.image_shape != expected_shape:
                raise ValueError(
                    f"Task {task.task_id!r} image_shape {task.image_shape} differs from "
                    f"sequence image_shape {expected_shape}."
                )
            by_id[task.task_id] = task

        self.tasks: tuple[ContinualTask, ...] = task_tuple
        self.benchmark_name = benchmark_name
        self.sequence_config = dict(sequence_config or {})
        self.metadata = dict(metadata or {})
        self._tasks_by_id = by_id

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self) -> Iterator[ContinualTask]:
        return iter(self.tasks)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return item in self._tasks_by_id
        if isinstance(item, ContinualTask):
            return item.task_id in self._tasks_by_id
        return False

    @overload
    def __getitem__(self, key: int) -> ContinualTask: ...

    @overload
    def __getitem__(self, key: slice) -> tuple[ContinualTask, ...]: ...

    @overload
    def __getitem__(self, key: str) -> ContinualTask: ...

    def __getitem__(
        self, key: int | slice | str
    ) -> ContinualTask | tuple[ContinualTask, ...]:
        if isinstance(key, str):
            return self.get_by_id(key)
        return self.tasks[key]

    @property
    def task_ids(self) -> tuple[str, ...]:
        """Ordered tuple of task IDs in the sequence."""
        return tuple(task.task_id for task in self.tasks)

    def get_by_index(self, index: int) -> ContinualTask:
        """Retrieve a task by its integer position."""
        return self.tasks[index]

    def get_by_id(self, task_id: str) -> ContinualTask:
        """Retrieve a task by its unique ``task_id``."""
        if task_id not in self._tasks_by_id:
            raise KeyError(f"Unknown task_id: {task_id!r}.")
        return self._tasks_by_id[task_id]

    def to_metadata_dict(self, include_full_transform: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable summary of the full task sequence."""
        return {
            "benchmark_name": self.benchmark_name,
            "num_tasks": len(self.tasks),
            "task_ids": list(self.task_ids),
            "sequence_config": dict(self.sequence_config),
            "metadata": dict(self.metadata),
            "tasks": [
                task.to_metadata_dict(include_full_transform=include_full_transform)
                for task in self.tasks
            ],
        }
