"""Unit tests for Milestone 13: Label-Permuted MNIST and optimizer protocol support."""

import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from research.analysis.plasticity_metrics import evaluate_sub_epoch_probe
from research.datasets.label_permuted_mnist import (
    LabelPermutedImageDataset,
    LabelPermutedMNISTConfig,
    build_label_permuted_mnist,
    build_label_permuted_mnist_probe_task,
    create_label_permuted_mnist_probe_task_from_datasets,
    create_label_permuted_mnist_tasks_from_datasets,
)
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    create_permuted_mnist_tasks_from_datasets,
)
from research.datasets.tasks import TaskSequence
from research.models.mlp import BaselineMLP
from research.training.baseline import create_optimizer, validate_optimizer_name
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    run_plasticity_probe_experiment,
)


def _make_synthetic_dataset(num_samples: int = 30, seed: int = 13) -> Dataset:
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


class _FakeMNISTForLabelPermuted(Dataset):
    """Lightweight offline drop-in mimicking torchvision.datasets.MNIST."""

    def __init__(self, root: str, train: bool = True, transform=None, download: bool = True):
        del root, download
        self.transform = transform
        n = 30 if train else 15
        rng = np.random.default_rng(101 if train else 202)
        self._images = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
        self._labels = [int(i % 10) for i in range(n)]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int):
        pil_img = Image.fromarray(self._images[index], mode="L")
        img = self.transform(pil_img) if self.transform is not None else pil_img
        return img, self._labels[index]


class TestLabelPermutedMNISTAndOptimizers(unittest.TestCase):
    """Verify Label-Permuted MNIST task generation and Adam optimizer support."""

    def test_identity_task0_distinct_label_permutations_and_zero_copy(self) -> None:
        base_train = _make_synthetic_dataset(30, seed=1)
        base_test = _make_synthetic_dataset(15, seed=2)
        cfg = LabelPermutedMNISTConfig(num_tasks=10, seed=42)

        seq = create_label_permuted_mnist_tasks_from_datasets(base_train, base_test, cfg)
        self.assertIsInstance(seq, TaskSequence)
        self.assertEqual(len(seq), 10)
        self.assertEqual(seq[0].task_id, "label_permuted_mnist_task_00")
        self.assertTrue(seq[0].transform_info["is_identity"])
        self.assertEqual(seq[0].transform_info["label_permutation"], list(range(10)))

        hashes = set()
        for idx, task in enumerate(seq):
            self.assertEqual(task.transform_info["type"], "label_permutation")
            h = task.transform_info["permutation_sha256"]
            self.assertNotIn(h, hashes)
            hashes.add(h)

            perm = task.train_dataset.label_permutation
            self.assertTrue(torch.equal(perm, task.test_dataset.label_permutation))
            self.assertIs(task.train_dataset.base_dataset, base_train)
            self.assertIs(task.test_dataset.base_dataset, base_test)

            # Images remain identical across all tasks; labels obey bijection sigma_t(y).
            for sample_idx in range(10):
                base_img, base_lbl = base_train[sample_idx]
                task_img, task_lbl = task.train_dataset[sample_idx]
                self.assertTrue(torch.equal(task_img, base_img))
                self.assertEqual(task_lbl, int(perm[base_lbl].item()))
                if idx > 0:
                    self.assertFalse(task.transform_info["is_identity"])

        probe = build_label_permuted_mnist_probe_task(seq, probe_seed=20042)
        self.assertEqual(probe.transform_info["type"], "label_permutation")
        self.assertTrue(probe.transform_info["is_probe_task"])
        self.assertNotIn(probe.transform_info["permutation_sha256"], hashes)

    def test_build_label_permuted_mnist_with_fake_dataset_cls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            seq = build_label_permuted_mnist(
                LabelPermutedMNISTConfig(num_tasks=4, seed=42, data_dir=tmpdir, download=False),
                dataset_cls=_FakeMNISTForLabelPermuted,
            )
            self.assertEqual(len(seq), 4)
            img0, lbl0 = seq[0].train_dataset[0]
            img1, lbl1 = seq[1].train_dataset[0]
            self.assertEqual(tuple(img0.shape), (1, 28, 28))
            self.assertTrue(torch.equal(img0, img1))
            self.assertEqual(
                lbl1, int(seq[1].train_dataset.label_permutation[lbl0].item())
            )

    def test_validation_and_probe_type_mismatch(self) -> None:
        base_train = _make_synthetic_dataset(20, seed=3)
        base_test = _make_synthetic_dataset(10, seed=4)

        with self.assertRaises(ValueError):
            LabelPermutedImageDataset(base_train, torch.tensor([0, 0, 2, 3, 4, 5, 6, 7, 8, 9]))
        with self.assertRaises(ValueError):
            validate_optimizer_name("rmsprop")

        perm_seq = create_permuted_mnist_tasks_from_datasets(
            base_train, base_test, PermutedMNISTConfig(num_tasks=2, seed=42)
        )
        label_probe = create_label_permuted_mnist_probe_task_from_datasets(
            base_train, base_test, probe_seed=20042
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PlasticityProbeConfig(
                num_history_tasks=2,
                history_epochs_per_task=1,
                probe_epochs=1,
                batch_size=10,
                hidden_dim=16,
                device="cpu",
                data_dir=tmpdir,
                checkpoint_dir=tmpdir,
                results_dir=tmpdir,
            )
            with self.assertRaises(ValueError):
                run_plasticity_probe_experiment(
                    perm_seq,
                    label_probe,
                    cfg,
                    experiment_prefix="test_mismatch",
                    verbose=False,
                )

    def test_adam_optimizer_end_to_end_probe_and_sub_epoch(self) -> None:
        base_train = _make_synthetic_dataset(24, seed=5)
        base_test = _make_synthetic_dataset(12, seed=6)
        seq = create_label_permuted_mnist_tasks_from_datasets(
            base_train, base_test, LabelPermutedMNISTConfig(num_tasks=3, seed=42)
        )
        probe = build_label_permuted_mnist_probe_task(seq, probe_seed=20042)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PlasticityProbeConfig(
                num_history_tasks=3,
                history_epochs_per_task=1,
                probe_epochs=2,
                batch_size=12,
                test_batch_size=12,
                learning_rate=0.001,
                optimizer_name="adam",
                hidden_dim=16,
                device="cpu",
                probe_stage_indices=(0, 2),
                data_dir=tmpdir,
                checkpoint_dir=tmpdir,
                results_dir=tmpdir,
            )
            res = run_plasticity_probe_experiment(
                history_sequence=seq,
                probe_task=probe,
                config=cfg,
                experiment_prefix="test_m13_adam",
                verbose=False,
            )
            self.assertEqual(len(res.stage_comparisons), 2)
            self.assertEqual([c.stage_index for c in res.stage_comparisons], [0, 2])

            tr_loader, te_loader = probe.make_dataloaders(
                batch_size=12, test_batch_size=12, shuffle_train=True, seed=20042
            )
            model = BaselineMLP(hidden_dim=16)
            opt = create_optimizer(model, optimizer_name="adam", learning_rate=0.001)
            self.assertIsInstance(opt, torch.optim.Adam)
            pts, elapsed = evaluate_sub_epoch_probe(
                model,
                tr_loader,
                te_loader,
                learning_rate=0.001,
                optimizer_name="adam",
                eval_steps=(0, 1, 2),
                device=torch.device("cpu"),
            )
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertEqual([p.step for p in pts], [0, 1, 2])
