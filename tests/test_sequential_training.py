"""Unit tests for Milestone 9: sequential continual learning, cross-task eval, and forgetting."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import Dataset

from research.datasets.permuted_mnist import PermutedImageDataset, generate_task_permutation
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.training.baseline import load_model_from_checkpoint
from research.training.continual import (
    ForgettingSummary,
    SequentialExperimentResult,
    SequentialTrainingConfig,
    compute_forgetting_metrics,
    create_unique_experiment_id,
    run_sequential_experiment,
)


class _SyntheticBaseDataset(Dataset):
    """Compact deterministic 3-class (1, 4, 4) dataset for fast offline continual tests."""

    def __init__(self, num_per_class: int = 12, seed: int = 10) -> None:
        gen = torch.Generator().manual_seed(seed)
        imgs = []
        lbls = []
        for cls in range(3):
            x = torch.randn(num_per_class, 1, 4, 4, generator=gen) * 0.2
            x[:, 0, cls, :] += 2.0
            imgs.append(x)
            lbls.extend([cls] * num_per_class)
        self.images = torch.cat(imgs, dim=0)
        self.labels = lbls

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]


def _make_synthetic_task_sequence(num_tasks: int = 3, seed: int = 42) -> TaskSequence:
    base_train = _SyntheticBaseDataset(num_per_class=12, seed=1)
    base_test = _SyntheticBaseDataset(num_per_class=6, seed=2)
    tasks = []
    seen: set[str] = set()
    for t_idx in range(num_tasks):
        perm, digest, fixed = generate_task_permutation(
            num_pixels=16, seed=seed, task_index=t_idx, seen_hashes=seen
        )
        seen.add(digest)
        tasks.append(
            ContinualTask(
                task_id=f"synth_task_{t_idx:02d}",
                task_index=t_idx,
                train_dataset=PermutedImageDataset(base_train, perm),
                test_dataset=PermutedImageDataset(base_test, perm),
                classes=(0, 1, 2),
                image_shape=(1, 4, 4),
                transform_info={
                    "type": "pixel_permutation",
                    "is_identity": t_idx == 0,
                    "fixed_points": fixed,
                    "permutation_sha256": digest,
                },
                metadata={"benchmark": "SyntheticPermuted"},
            )
        )
    return TaskSequence(tasks, benchmark_name="SyntheticPermuted")


class TestSequentialContinualLearning(unittest.TestCase):
    """Verify sequential training, no-reset continuity, cross-task eval, and forgetting."""

    def test_forgetting_metric_manual_calculations(self) -> None:
        # Matrix where Task 0 peaks at stage 1 (0.92) before dropping at stage 2 (0.62).
        acc_mat = [
            [0.80, 0.20, 0.30],
            [0.92, 0.85, 0.25],
            [0.62, 0.80, 0.88],
        ]
        summary = compute_forgetting_metrics(acc_mat, task_ids=["t0", "t1", "t2"])
        self.assertIsInstance(summary, ForgettingSummary)

        f0, f1, f2 = summary.per_task
        self.assertTrue(f0.applicable)
        self.assertEqual(f0.max_accuracy_stage, 1)
        self.assertAlmostEqual(f0.max_accuracy, 0.92, places=12)
        self.assertAlmostEqual(f0.final_accuracy, 0.62, places=12)
        self.assertAlmostEqual(f0.forgetting, 0.30, places=12)

        self.assertTrue(f1.applicable)
        self.assertEqual(f1.max_accuracy_stage, 1)
        self.assertAlmostEqual(f1.forgetting, 0.05, places=12)

        self.assertFalse(f2.applicable)
        self.assertAlmostEqual(f2.forgetting, 0.0, places=12)

        self.assertAlmostEqual(summary.mean_forgetting_prior_tasks, 0.175, places=12)

        with self.assertRaises(ValueError):
            compute_forgetting_metrics([[0.5, 0.5]])  # non-square

    def test_sequential_training_no_reset_eval_checkpoints_and_results(self) -> None:
        seq = _make_synthetic_task_sequence(num_tasks=3, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = SequentialTrainingConfig(
                num_tasks=3,
                epochs_per_task=4,
                batch_size=12,
                test_batch_size=9,
                learning_rate=0.2,
                hidden_dim=16,
                seed=42,
                device="cpu",
                checkpoint_dir=root / "checkpoints",
                results_dir=root / "results",
            )

            stage_start_weights: list[dict[str, torch.Tensor]] = []
            stage_end_weights: list[dict[str, torch.Tensor]] = []
            model = BaselineMLP(input_dim=16, hidden_dim=16, output_dim=3)
            initial_weights = {k: v.clone() for k, v in model.state_dict().items()}

            def _capture_stage(stage) -> None:
                stage_end_weights.append({k: v.clone() for k, v in model.state_dict().items()})
                if stage.stage_index < len(seq) - 1:
                    stage_start_weights.append({k: v.clone() for k, v in model.state_dict().items()})

            # Capture exact starting weights for Task 0 before training.
            stage_start_weights.append(initial_weights)
            result = run_sequential_experiment(
                task_sequence=seq,
                config=cfg,
                model=model,
                on_stage_complete=_capture_stage,
            )

            self.assertIsInstance(result, SequentialExperimentResult)
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.task_ids, ("synth_task_00", "synth_task_01", "synth_task_02"))
            self.assertEqual(len(result.stages), 3)

            # Confirm parameters changed in every task AND Task k started from Task k-1's end weights.
            for idx in range(3):
                changed = any(
                    not torch.equal(stage_start_weights[idx][k], stage_end_weights[idx][k])
                    for k in initial_weights
                )
                self.assertTrue(changed, f"Parameters did not change during stage {idx}.")

            # Accuracy & loss matrices are 3x3 with valid bounds and relation tags.
            self.assertEqual(len(result.accuracy_matrix), 3)
            self.assertEqual(len(result.loss_matrix), 3)
            for s_idx, stage in enumerate(result.stages):
                self.assertEqual(len(stage.epochs), 4)
                self.assertEqual(len(stage.evaluations), 3)
                for ev in stage.evaluations:
                    expected_rel = (
                        "past" if ev.eval_task_index < s_idx
                        else ("current" if ev.eval_task_index == s_idx else "future")
                    )
                    self.assertEqual(ev.relation, expected_rel)
                    self.assertTrue(0.0 <= ev.test_accuracy <= 1.0)
                    self.assertTrue(np.isfinite(ev.test_loss))

            # Verify checkpoints exist per task and restore exact stage weights.
            self.assertEqual(len(result.checkpoint_paths), 3)
            for idx, ckpt_path in enumerate(result.checkpoint_paths):
                self.assertTrue(Path(ckpt_path).exists())
                restored, payload = load_model_from_checkpoint(ckpt_path, device="cpu")
                self.assertEqual(payload["task_index"], idx)
                self.assertEqual(payload["experiment_id"], result.experiment_id)
                self.assertEqual(payload["seed"], 42)
                for k, tensor in stage_end_weights[idx].items():
                    self.assertTrue(torch.equal(restored.state_dict()[k], tensor))

            # Verify structured results files (raw_metrics.json, summary.json, accuracy_matrix.csv).
            res_dir = Path(result.results_dir)
            raw_data = json.loads((res_dir / "raw_metrics.json").read_text(encoding="utf-8"))
            summary_data = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_data["experiment_id"], result.experiment_id)
            self.assertEqual(raw_data["status"], "completed")
            self.assertEqual(summary_data["accuracy_matrix"], raw_data["accuracy_matrix"])

            with (res_dir / "accuracy_matrix.csv").open("r", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 4)  # header + 3 stages

    def test_reproducibility_unique_ids_and_failed_run_preservation(self) -> None:
        seq = _make_synthetic_task_sequence(num_tasks=2, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = SequentialTrainingConfig(
                num_tasks=2,
                epochs_per_task=2,
                batch_size=12,
                test_batch_size=9,
                learning_rate=0.1,
                hidden_dim=12,
                seed=77,
                device="cpu",
                checkpoint_dir=root / "checkpoints",
                results_dir=root / "results",
            )
            r1 = run_sequential_experiment(seq, cfg)
            r2 = run_sequential_experiment(seq, cfg)
            self.assertNotEqual(r1.experiment_id, r2.experiment_id)
            self.assertEqual(r1.accuracy_matrix, r2.accuracy_matrix)

            # Explicit uniqueness collision check.
            id_a = create_unique_experiment_id("exp", 42, root / "results", root / "checkpoints")
            (root / "results" / id_a).mkdir(parents=True)
            id_b = create_unique_experiment_id("exp", 42, root / "results", root / "checkpoints")
            self.assertNotEqual(id_a, id_b)

            # Failed run preserves raw_metrics.json with status="failed".
            bad_model = BaselineMLP(input_dim=999, hidden_dim=8, output_dim=3)
            with self.assertRaises(ValueError):
                run_sequential_experiment(seq, cfg, model=bad_model, experiment_prefix="failtest")
            failed_dirs = [p for p in (root / "results").iterdir() if p.name.startswith("failtest_")]
            self.assertEqual(len(failed_dirs), 1)
            failed_raw = json.loads((failed_dirs[0] / "raw_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_raw["status"], "failed")
            self.assertIn("ValueError", failed_raw["error"])

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(num_tasks=0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(epochs_per_task=0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(batch_size=0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(test_batch_size=0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(learning_rate=0.0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(hidden_dim=0)
        with self.assertRaises(ValueError):
            SequentialTrainingConfig(seed=-1)


if __name__ == "__main__":
    unittest.main()
