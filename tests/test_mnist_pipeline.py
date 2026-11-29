"""Unit tests for Milestone 6: MNIST data pipeline (offline via synthetic fixtures)."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from research.datasets.mnist import (
    MNIST_MEAN,
    MNIST_STD,
    MNISTConfig,
    MNISTDataBundle,
    build_mnist_transform,
    load_mnist,
)


class _FakeMNISTDataset(Dataset):
    """Lightweight synthetic drop-in replacement for ``torchvision.datasets.MNIST``."""

    recorded_calls: list[dict[str, object]] = []

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform=None,
        download: bool = True,
    ) -> None:
        _FakeMNISTDataset.recorded_calls.append(
            {
                "root": root,
                "train": train,
                "download": download,
            }
        )
        self.train = train
        self.transform = transform
        num_samples = 24 if train else 12

        rng = np.random.default_rng(100 if train else 200)
        self._images = rng.integers(0, 256, size=(num_samples, 28, 28), dtype=np.uint8)
        # Ensure boundary pixels 0 and 255 exist for normalization tests.
        self._images[0, 0, 0] = 0
        self._images[0, 0, 1] = 255
        self._labels = [int(i % 10) for i in range(num_samples)]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int):
        pil_img = Image.fromarray(self._images[index], mode="L")
        img = self.transform(pil_img) if self.transform is not None else pil_img
        return img, self._labels[index]


class TestMNISTPipeline(unittest.TestCase):
    """Verify tensor shapes, normalization, label types, DataLoaders, and shuffling."""

    def setUp(self) -> None:
        _FakeMNISTDataset.recorded_calls.clear()

    def test_transform_normalization_and_unnormalized_range(self) -> None:
        raw = np.array([[0, 255]], dtype=np.uint8)
        pil_img = Image.fromarray(raw, mode="L")

        norm_tf = build_mnist_transform(normalize=True)
        norm_tensor = norm_tf(pil_img)
        self.assertEqual(norm_tensor.dtype, torch.float32)
        self.assertEqual(tuple(norm_tensor.shape), (1, 1, 2))
        expected_zero = (0.0 - MNIST_MEAN[0]) / MNIST_STD[0]
        expected_one = (1.0 - MNIST_MEAN[0]) / MNIST_STD[0]
        self.assertAlmostEqual(float(norm_tensor[0, 0, 0]), expected_zero, places=5)
        self.assertAlmostEqual(float(norm_tensor[0, 0, 1]), expected_one, places=5)

        unnorm_tf = build_mnist_transform(normalize=False)
        unnorm_tensor = unnorm_tf(pil_img)
        self.assertAlmostEqual(float(unnorm_tensor[0, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(unnorm_tensor[0, 0, 1]), 1.0, places=6)

    def test_load_mnist_shapes_labels_batches_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = MNISTConfig(
                data_dir=Path(tmpdir) / "mnist_data",
                batch_size=8,
                test_batch_size=5,
                shuffle_train=True,
                download=True,
                seed=42,
            )
            bundle = load_mnist(cfg, dataset_cls=_FakeMNISTDataset)

            self.assertIsInstance(bundle, MNISTDataBundle)
            self.assertEqual(bundle.num_classes, 10)
            self.assertEqual(bundle.image_shape, (1, 28, 28))
            self.assertEqual(len(bundle.train_dataset), 24)
            self.assertEqual(len(bundle.test_dataset), 12)
            self.assertFalse(cfg.shuffle_test)

            # Verify train=True and train=False splits were requested separately.
            self.assertEqual(len(_FakeMNISTDataset.recorded_calls), 2)
            self.assertTrue(_FakeMNISTDataset.recorded_calls[0]["train"])
            self.assertFalse(_FakeMNISTDataset.recorded_calls[1]["train"])

            # Single item checks
            img, lbl = bundle.train_dataset[0]
            self.assertEqual(tuple(img.shape), (1, 28, 28))
            self.assertEqual(img.dtype, torch.float32)
            self.assertIsInstance(lbl, int)
            self.assertTrue(0 <= lbl <= 9)

            # Train batch checks
            train_imgs, train_lbls = next(iter(bundle.train_loader))
            self.assertEqual(tuple(train_imgs.shape), (8, 1, 28, 28))
            self.assertEqual(train_imgs.dtype, torch.float32)
            self.assertEqual(tuple(train_lbls.shape), (8,))
            self.assertEqual(train_lbls.dtype, torch.int64)
            self.assertTrue(torch.all((train_lbls >= 0) & (train_lbls <= 9)))

            # Test batch checks (preserves unshuffled deterministic order)
            test_imgs, test_lbls = next(iter(bundle.test_loader))
            self.assertEqual(tuple(test_imgs.shape), (5, 1, 28, 28))
            self.assertEqual(tuple(test_lbls.shape), (5,))
            self.assertEqual(test_lbls.tolist(), [0, 1, 2, 3, 4])

    def test_configurable_shuffling_and_seeded_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            unshuffled_cfg = MNISTConfig(
                data_dir=tmpdir,
                batch_size=24,
                shuffle_train=False,
                seed=42,
            )
            b_unshuffled = load_mnist(unshuffled_cfg, dataset_cls=_FakeMNISTDataset)
            _, lbls_unshuffled = next(iter(b_unshuffled.train_loader))
            expected_sequential = [int(i % 10) for i in range(24)]
            self.assertEqual(lbls_unshuffled.tolist(), expected_sequential)

            shuffled_cfg_1 = MNISTConfig(
                data_dir=tmpdir,
                batch_size=24,
                shuffle_train=True,
                seed=77,
            )
            shuffled_cfg_2 = MNISTConfig(
                data_dir=tmpdir,
                batch_size=24,
                shuffle_train=True,
                seed=77,
            )
            b_shuf_1 = load_mnist(shuffled_cfg_1, dataset_cls=_FakeMNISTDataset)
            b_shuf_2 = load_mnist(shuffled_cfg_2, dataset_cls=_FakeMNISTDataset)

            _, lbls_1 = next(iter(b_shuf_1.train_loader))
            _, lbls_2 = next(iter(b_shuf_2.train_loader))

            self.assertNotEqual(lbls_1.tolist(), expected_sequential)
            self.assertEqual(lbls_1.tolist(), lbls_2.tolist())

    def test_config_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            MNISTConfig(batch_size=0)
        with self.assertRaises(ValueError):
            MNISTConfig(batch_size=True)
        with self.assertRaises(ValueError):
            MNISTConfig(batch_size=16, test_batch_size=0)
        with self.assertRaises(ValueError):
            MNISTConfig(num_workers=-1)

    @unittest.skipUnless(
        os.environ.get("RUN_MNIST_INTEGRATION") == "1",
        "Optional live MNIST download test; set RUN_MNIST_INTEGRATION=1 to run.",
    )
    def test_optional_live_mnist_integration(self) -> None:
        bundle = load_mnist(MNISTConfig(batch_size=32, shuffle_train=False, download=True))
        self.assertEqual(len(bundle.train_dataset), 60000)
        self.assertEqual(len(bundle.test_dataset), 10000)
        imgs, lbls = next(iter(bundle.train_loader))
        self.assertEqual(tuple(imgs.shape), (32, 1, 28, 28))
        self.assertEqual(tuple(lbls.shape), (32,))


if __name__ == "__main__":
    unittest.main()
