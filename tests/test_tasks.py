"""Unit tests for Milestone 8: generic ContinualTask and TaskSequence abstractions."""

import unittest

import torch
from torch.utils.data import Subset, TensorDataset

from research.datasets.tasks import ContinualTask, TaskSequence


def _make_dummy_dataset(num_samples: int = 8, num_classes: int = 10) -> TensorDataset:
    images = torch.randn(num_samples, 1, 28, 28)
    labels = torch.arange(num_samples, dtype=torch.int64) % num_classes
    return TensorDataset(images, labels)


class TestTaskAbstractions(unittest.TestCase):
    """Verify task metadata, ordering, indexing, iteration, and extensibility."""

    def test_task_metadata_and_sequence_operations(self) -> None:
        t0 = ContinualTask(
            task_id="task_a",
            task_index=0,
            train_dataset=_make_dummy_dataset(10),
            test_dataset=_make_dummy_dataset(4),
            classes=tuple(range(10)),
            image_shape=(1, 28, 28),
            transform_info={"type": "identity"},
            metadata={"benchmark": "Synthetic"},
            task_config={"seed": 42},
        )
        t1 = ContinualTask(
            task_id="task_b",
            task_index=1,
            train_dataset=_make_dummy_dataset(12),
            test_dataset=_make_dummy_dataset(6),
            classes=tuple(range(10)),
            image_shape=(1, 28, 28),
            transform_info={"type": "permuted"},
            metadata={"benchmark": "Synthetic"},
            task_config={"seed": 42},
        )

        seq = TaskSequence([t0, t1], benchmark_name="SyntheticStream")
        self.assertEqual(len(seq), 2)
        self.assertEqual(seq.task_ids, ("task_a", "task_b"))
        self.assertEqual([t.task_id for t in seq], ["task_a", "task_b"])
        self.assertIs(seq[0], t0)
        self.assertIs(seq[-1], t1)
        self.assertIs(seq["task_a"], t0)
        self.assertIs(seq.get_by_index(1), t1)
        self.assertIs(seq.get_by_id("task_b"), t1)
        self.assertIn("task_a", seq)
        self.assertIn(t1, seq)

        meta = seq.to_metadata_dict()
        self.assertEqual(meta["benchmark_name"], "SyntheticStream")
        self.assertEqual(meta["num_tasks"], 2)
        self.assertEqual(meta["tasks"][0]["train_size"], 10)
        self.assertEqual(meta["tasks"][1]["test_size"], 6)

        # Verify task DataLoader helper works cleanly.
        tr_loader, te_loader = t0.make_dataloaders(batch_size=4, test_batch_size=2, seed=42)
        tr_imgs, _ = next(iter(tr_loader))
        te_imgs, _ = next(iter(te_loader))
        self.assertEqual(tuple(tr_imgs.shape), (4, 1, 28, 28))
        self.assertEqual(tuple(te_imgs.shape), (2, 1, 28, 28))

    def test_extensibility_for_class_split_style_tasks(self) -> None:
        base_train = _make_dummy_dataset(20, num_classes=4)
        base_test = _make_dummy_dataset(8, num_classes=4)

        split_0 = ContinualTask(
            task_id="split_0_1",
            task_index=0,
            train_dataset=Subset(base_train, [i for i in range(20) if int(base_train[i][1]) in (0, 1)]),
            test_dataset=Subset(base_test, [i for i in range(8) if int(base_test[i][1]) in (0, 1)]),
            classes=(0, 1),
            image_shape=(1, 28, 28),
            transform_info={"type": "class_subset"},
        )
        split_1 = ContinualTask(
            task_id="split_2_3",
            task_index=1,
            train_dataset=Subset(base_train, [i for i in range(20) if int(base_train[i][1]) in (2, 3)]),
            test_dataset=Subset(base_test, [i for i in range(8) if int(base_test[i][1]) in (2, 3)]),
            classes=(2, 3),
            image_shape=(1, 28, 28),
            transform_info={"type": "class_subset"},
        )

        seq = TaskSequence([split_0, split_1], benchmark_name="SplitSynthetic")
        self.assertEqual(seq[0].classes, (0, 1))
        self.assertEqual(seq[1].classes, (2, 3))

    def test_validation_errors(self) -> None:
        ds = _make_dummy_dataset(4)
        empty = _make_dummy_dataset(0)

        with self.assertRaises(ValueError):
            ContinualTask("", 0, ds, ds, (0, 1), (1, 28, 28))
        with self.assertRaises(ValueError):
            ContinualTask("t0", -1, ds, ds, (0, 1), (1, 28, 28))
        with self.assertRaises(ValueError):
            ContinualTask("t0", 0, empty, ds, (0, 1), (1, 28, 28))
        with self.assertRaises(ValueError):
            ContinualTask("t0", 0, ds, ds, (0, 0), (1, 28, 28))

        t0 = ContinualTask("t0", 0, ds, ds, (0, 1), (1, 28, 28))
        t0_dup = ContinualTask("t0", 1, ds, ds, (0, 1), (1, 28, 28))
        t1_bad_idx = ContinualTask("t1", 2, ds, ds, (0, 1), (1, 28, 28))
        t1_bad_shape = ContinualTask(
            "t1", 1, TensorDataset(torch.randn(4, 1, 14, 14), torch.zeros(4)), ds, (0, 1), (1, 14, 14)
        )

        with self.assertRaises(ValueError):
            TaskSequence([], benchmark_name="Empty")
        with self.assertRaises(ValueError):
            TaskSequence([t0, t0_dup], benchmark_name="DupID")
        with self.assertRaises(ValueError):
            TaskSequence([t0, t1_bad_idx], benchmark_name="BadIdx")
        with self.assertRaises(ValueError):
            TaskSequence([t0, t1_bad_shape], benchmark_name="BadShape")

        seq = TaskSequence([t0], benchmark_name="Single")
        with self.assertRaises(KeyError):
            _ = seq["missing"]


if __name__ == "__main__":
    unittest.main()
