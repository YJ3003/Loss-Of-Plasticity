"""Dataset loading pipelines for the PyTorch research engine."""

from research.datasets.label_permuted_mnist import (
    LabelPermutedImageDataset,
    LabelPermutedMNISTConfig,
    build_label_permuted_mnist,
    build_label_permuted_mnist_probe_task,
    create_label_permuted_mnist_probe_task_from_datasets,
    create_label_permuted_mnist_tasks_from_datasets,
    generate_label_permutation,
)
from research.datasets.mnist import (
    DEFAULT_DATA_DIR,
    MNIST_IMAGE_SHAPE,
    MNIST_MEAN,
    MNIST_NUM_CLASSES,
    MNIST_STD,
    MNISTConfig,
    MNISTDataBundle,
    build_mnist_transform,
    create_mnist_dataloaders,
    load_mnist,
)
from research.datasets.permuted_mnist import (
    PermutedImageDataset,
    PermutedMNISTConfig,
    build_permuted_mnist,
    build_permuted_mnist_probe_task,
    create_permuted_mnist_probe_task_from_datasets,
    create_permuted_mnist_tasks_from_datasets,
    generate_task_permutation,
)
from research.datasets.tasks import ContinualTask, TaskSequence

__all__ = [
    "ContinualTask",
    "DEFAULT_DATA_DIR",
    "LabelPermutedImageDataset",
    "LabelPermutedMNISTConfig",
    "MNISTConfig",
    "MNISTDataBundle",
    "MNIST_IMAGE_SHAPE",
    "MNIST_MEAN",
    "MNIST_NUM_CLASSES",
    "MNIST_STD",
    "PermutedImageDataset",
    "PermutedMNISTConfig",
    "TaskSequence",
    "build_label_permuted_mnist",
    "build_label_permuted_mnist_probe_task",
    "build_mnist_transform",
    "build_permuted_mnist",
    "build_permuted_mnist_probe_task",
    "create_label_permuted_mnist_probe_task_from_datasets",
    "create_label_permuted_mnist_tasks_from_datasets",
    "create_mnist_dataloaders",
    "create_permuted_mnist_probe_task_from_datasets",
    "create_permuted_mnist_tasks_from_datasets",
    "generate_label_permutation",
    "generate_task_permutation",
    "load_mnist",
]
