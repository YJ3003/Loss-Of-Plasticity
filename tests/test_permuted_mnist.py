"""Unit tests for Milestone 8: Permuted MNIST task generator (offline via fixtures)."""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, TensorDataset

from research.datasets.permuted_mnist import (
    PermutedImageDataset,
    PermutedMNISTConfig,
    build_permuted_mnist,
    create_permuted_mnist_tasks_from_datasets,
)
from research.datasets.tasks import TaskSequence


def _make_synthetic_image_dataset(num_samples: int = 20, seed: int = 7) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed)
    images = torch.randn(num_samples, 1, 28, 28, dtype=torch.float32, generator=gen)
    labels = [int(i % 10) for i in range(num_samples)]

    class _IndexedTensorDataset(Dataset):
        def __init__(self, imgs: torch.Tensor, lbls: list[int]) -> None:
            self.imgs = imgs
            self.lbls = lbls

        def __len__(self) -> int:
            return len(self.lbls)

        def __getitem__(self, index: int):
            return self.imgs[index], self.lbls[index]

    return _IndexedTensorDataset(images, labels)


class _FakeMNISTForPermuted(Dataset):
    """Lightweight offline drop-in matching torchvision.datasets.MNIST."""

    def __init__(self, root: str, train: bool = True, transform=None, download: bool = True):
        del root, download
        self.transform = transform
        n = 20 if train else 10
        rng = np.random.default_rng(11 if train else 22)
        self._images = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
        self._labels = [int(i % 10) for i in range(n)]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int):
        pil_img = Image.fromarray(self._images[index], mode="L")
        img = self.transform(pil_img) if self.transform is not None else pil_img
        return img, self._labels[index]


class TestPermutedMNIST(unittest.TestCase):
    """Verify Permuted MNIST permutations, reproducibility, consistency, and efficiency."""

    def test_task_0_identity_and_distinct_subsequent_permutations(self) -> None:
        base_train = _make_synthetic_image_dataset(20, seed=1)
        base_test = _make_synthetic_image_dataset(10, seed=2)
        cfg = PermutedMNISTConfig(num_tasks=5, seed=42)

        seq = create_permuted_mnist_tasks_from_datasets(base_train, base_test, cfg)
        self.assertIsInstance(seq, TaskSequence)
        self.assertEqual(len(seq), 5)
        self.assertEqual(
            seq.task_ids,
            (
                "permuted_mnist_task_00",
                "permuted_mnist_task_01",
                "permuted_mnist_task_02",
                "permuted_mnist_task_03",
                "permuted_mnist_task_04",
            ),
        )

        # Task 0 preserves original pixel ordering identically.
        t0 = seq[0]
        self.assertTrue(t0.transform_info["is_identity"])
        self.assertTrue(
            torch.equal(t0.train_dataset.permutation, torch.arange(784, dtype=torch.int64))
        )
        for idx in range(5):
            img_0, lbl_0 = t0.train_dataset[idx]
            img_base, lbl_base = base_train[idx]
            self.assertTrue(torch.equal(img_0, img_base))
            self.assertEqual(lbl_0, lbl_base)

        # All tasks have distinct permutations and transform images differently.
        hashes = [task.transform_info["permutation_sha256"] for task in seq]
        self.assertEqual(len(set(hashes)), 5)

        sample_imgs = [task.train_dataset[0][0] for task in seq]
        for i in range(len(sample_imgs)):
            for j in range(i + 1, len(sample_imgs)):
                self.assertFalse(torch.equal(sample_imgs[i], sample_imgs[j]))

    def test_reproducibility_across_runs_and_task_counts(self) -> None:
        base_train = _make_synthetic_image_dataset(16, seed=3)
        base_test = _make_synthetic_image_dataset(8, seed=4)

        seq_3 = create_permuted_mnist_tasks_from_datasets(
            base_train, base_test, PermutedMNISTConfig(num_tasks=3, seed=42)
        )
        seq_5 = create_permuted_mnist_tasks_from_datasets(
            base_train, base_test, PermutedMNISTConfig(num_tasks=5, seed=42)
        )
        seq_alt = create_permuted_mnist_tasks_from_datasets(
            base_train, base_test, PermutedMNISTConfig(num_tasks=3, seed=99)
        )

        # Tasks 0..2 are identical regardless of whether 3 or 5 tasks were requested.
        for idx in range(3):
            self.assertTrue(
                torch.equal(
                    seq_3[idx].train_dataset.permutation,
                    seq_5[idx].train_dataset.permutation,
                )
            )
            self.assertEqual(
                seq_3[idx].transform_info["permutation_sha256"],
                seq_5[idx].transform_info["permutation_sha256"],
            )

        # Different seed produces different permutations for tasks > 0.
        self.assertFalse(
            torch.equal(
                seq_3[1].train_dataset.permutation,
                seq_alt[1].train_dataset.permutation,
            )
        )

    def test_train_test_consistency_shapes_dtypes_labels_and_sharing(self) -> None:
        base_train = _make_synthetic_image_dataset(12, seed=5)
        base_test = _make_synthetic_image_dataset(6, seed=6)
        seq = create_permuted_mnist_tasks_from_datasets(
            base_train, base_test, PermutedMNISTConfig(num_tasks=4, seed=123)
        )

        for task in seq:
            # No dataset duplication: every task shares the exact base objects.
            self.assertIs(task.train_dataset.base_dataset, base_train)
            self.assertIs(task.test_dataset.base_dataset, base_test)

            # Train and test share the identical permutation.
            perm_tr = task.train_dataset.permutation
            perm_te = task.test_dataset.permutation
            self.assertTrue(torch.equal(perm_tr, perm_te))

            # Shapes, dtypes, and labels are preserved; manual index check passes.
            for split_ds, orig_ds in (
                (task.train_dataset, base_train),
                (task.test_dataset, base_test),
            ):
                img, lbl = split_ds[0]
                orig_img, orig_lbl = orig_ds[0]
                self.assertEqual(tuple(img.shape), (1, 28, 28))
                self.assertEqual(img.dtype, torch.float32)
                self.assertEqual(lbl, orig_lbl)
                expected = orig_img.reshape(-1)[perm_tr].reshape(1, 28, 28)
                self.assertTrue(torch.equal(img, expected))

    def test_build_permuted_mnist_with_offline_dataset_cls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PermutedMNISTConfig(num_tasks=3, seed=42, data_dir=tmpdir, download=True)
            seq = build_permuted_mnist(cfg, dataset_cls=_FakeMNISTForPermuted)
            self.assertEqual(len(seq), 3)
            self.assertEqual(seq[0].train_size, 20)
            self.assertEqual(seq[0].test_size, 10)
            self.assertEqual(seq[2].image_shape, (1, 28, 28))

    def test_invalid_configs_and_wrapper_validation(self) -> None:
        with self.assertRaises(ValueError):
            PermutedMNISTConfig(num_tasks=0)
        with self.assertRaises(ValueError):
            PermutedMNISTConfig(seed=-1)
        with self.assertRaises(ValueError):
            PermutedMNISTConfig(seed=True)
        with self.assertRaises(ValueError):
            PermutedMNISTConfig(task_id_prefix="   ")

        base = _make_synthetic_image_dataset(4)
        # Non-bijection permutation (duplicate index) rejected
        bad_perm = torch.zeros(784, dtype=torch.int64)
        with self.assertRaises(ValueError):
            PermutedImageDataset(base, bad_perm)
        # Wrong permutation length rejected
        with self.assertRaises(ValueError):
            PermutedImageDataset(base, torch.arange(10, dtype=torch.int64))

    @unittest.skipUnless(
        os.environ.get("RUN_MNIST_INTEGRATION") == "1",
        "Optional live MNIST PermutedMNIST integration test; set RUN_MNIST_INTEGRATION=1.",
    )
    def test_optional_live_permuted_mnist_integration(self) -> None:
        seq = build_permuted_mnist(PermutedMNISTConfig(num_tasks=3, seed=42))
        self.assertEqual(len(seq), 3)
        self.assertEqual(seq[0].train_size, 60000)
        self.assertEqual(seq[0].test_size, 10000)


if __name__ == "__main__":
    unittest.main()
