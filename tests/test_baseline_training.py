"""Unit tests for Milestone 7: PyTorch baseline training, evaluation, and checkpoints."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research.models.mlp import BaselineMLP
from research.reproducibility import resolve_device, set_seed
from research.training.baseline import (
    BaselineTrainingConfig,
    EpochResult,
    TrainingSummary,
    evaluate_model,
    load_model_from_checkpoint,
    save_checkpoint,
    train_baseline,
)


def _make_synthetic_dataset(
    num_samples_per_class: int = 12,
    num_classes: int = 4,
    seed: int = 42,
) -> TensorDataset:
    """Create a small, deterministic, linearly separable synthetic image dataset."""
    gen = torch.Generator().manual_seed(seed)
    images = []
    labels = []
    for cls in range(num_classes):
        base = torch.randn(num_samples_per_class, 1, 28, 28, generator=gen) * 0.25
        # Give each class a distinct spatial signal patch so an MLP learns cleanly.
        base[:, 0, cls * 4 : (cls + 1) * 4, :] += 2.5
        images.append(base)
        labels.append(torch.full((num_samples_per_class,), cls, dtype=torch.int64))
    return TensorDataset(torch.cat(images, dim=0), torch.cat(labels, dim=0))


class TestBaselineTraining(unittest.TestCase):
    """Verify training loop, metrics, eval immutability, device handling, and checkpoints."""

    def test_synthetic_training_reduces_loss_and_learns_on_cpu(self) -> None:
        set_seed(seed=42, deterministic=True, device="cpu")
        train_ds = _make_synthetic_dataset(num_samples_per_class=16, num_classes=4, seed=1)
        test_ds = _make_synthetic_dataset(num_samples_per_class=8, num_classes=4, seed=2)

        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

        model = BaselineMLP(input_dim=784, hidden_dim=32, output_dim=4)
        cfg = BaselineTrainingConfig(
            learning_rate=0.1,
            epochs=8,
            batch_size=16,
            test_batch_size=16,
            hidden_dim=32,
            seed=42,
            device="cpu",
        )

        summary = train_baseline(model, train_loader, test_loader, cfg)
        self.assertIsInstance(summary, TrainingSummary)
        self.assertEqual(summary.device, "cpu")
        self.assertEqual(len(summary.epochs), 8)
        self.assertIsInstance(summary.epochs[0], EpochResult)

        self.assertLess(summary.final_train_loss, summary.initial_train_loss)
        self.assertLess(summary.final_test_loss, summary.initial_test_loss)
        self.assertGreater(summary.final_test_accuracy, summary.initial_test_accuracy)
        self.assertGreaterEqual(summary.final_test_accuracy, 0.90)

        self.assertGreater(summary.total_train_time_sec, 0.0)
        self.assertGreater(summary.total_eval_time_sec, 0.0)
        self.assertGreaterEqual(
            summary.total_elapsed_time_sec,
            summary.total_train_time_sec + summary.total_eval_time_sec,
        )
        self.assertGreater(summary.mean_train_samples_per_sec, 0.0)

    def test_evaluate_metric_correctness_across_unequal_batches(self) -> None:
        torch.manual_seed(7)
        model = BaselineMLP(input_dim=8, hidden_dim=6, output_dim=3)
        x = torch.randn(10, 8)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 1], dtype=torch.int64)

        # batch_size=4 yields uneven batch sizes: 4, 4, 2.
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        criterion = nn.CrossEntropyLoss()

        avg_loss, acc, eval_sec, num_samples = evaluate_model(
            model, loader, criterion, torch.device("cpu")
        )
        self.assertEqual(num_samples, 10)
        self.assertGreater(eval_sec, 0.0)

        with torch.no_grad():
            full_logits = model(x)
            expected_loss = float(criterion(full_logits, y).item())
            expected_acc = float((full_logits.argmax(dim=1) == y).float().mean().item())

        self.assertAlmostEqual(avg_loss, expected_loss, places=6)
        self.assertAlmostEqual(acc, expected_acc, places=6)

    def test_evaluation_does_not_update_weights_or_populate_gradients(self) -> None:
        model = BaselineMLP(input_dim=8, hidden_dim=6, output_dim=3)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        for p in model.parameters():
            self.assertIsNone(p.grad)

        loader = DataLoader(
            TensorDataset(torch.randn(12, 8), torch.randint(0, 3, (12,))),
            batch_size=4,
        )
        evaluate_model(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))

        for p in model.parameters():
            self.assertIsNone(p.grad)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        set_seed(seed=42, deterministic=True, device="cpu")
        train_ds = _make_synthetic_dataset(num_samples_per_class=8, num_classes=4, seed=5)
        loader = DataLoader(train_ds, batch_size=8, shuffle=True)

        model = BaselineMLP(input_dim=784, hidden_dim=16, output_dim=4)
        cfg = BaselineTrainingConfig(
            learning_rate=0.05,
            epochs=2,
            batch_size=8,
            test_batch_size=8,
            hidden_dim=16,
            seed=42,
            device="cpu",
        )
        summary = train_baseline(model, loader, loader, cfg)

        probe = torch.randn(4, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            expected_logits = model(probe)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "nested" / "model.pt"
            saved_path = save_checkpoint(ckpt_path, model, cfg, summary)
            self.assertTrue(saved_path.exists())

            restored_model, payload = load_model_from_checkpoint(saved_path, device="cpu")
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["model_config"], {"input_dim": 784, "hidden_dim": 16, "output_dim": 4})
            self.assertEqual(payload["training_config"]["epochs"], 2)
            self.assertAlmostEqual(
                payload["final_metrics"]["final_test_loss"],
                summary.final_test_loss,
                places=7,
            )

            with torch.no_grad():
                actual_logits = restored_model(probe)
            self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6))

    def test_config_validation_and_device_errors(self) -> None:
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(learning_rate=0.0)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(learning_rate=-0.1)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(learning_rate=True)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(epochs=0)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(batch_size=0)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(test_batch_size=0)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(hidden_dim=0)
        with self.assertRaises(ValueError):
            BaselineTrainingConfig(seed=-1)

        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            resolve_device("invalid_backend")


if __name__ == "__main__":
    unittest.main()
