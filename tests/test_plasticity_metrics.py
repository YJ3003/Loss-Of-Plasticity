"""Unit tests for Milestone 12: operational plasticity metrics, AUC, and seed stats."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from research.analysis.plasticity_metrics import (
    compare_probe_curves,
    compute_curve_metrics,
    evaluate_sub_epoch_probe,
    summarize_across_seeds,
    summarize_paired_differences,
)
from research.datasets.permuted_mnist import PermutedMNISTConfig, create_permuted_mnist_probe_task_from_datasets, create_permuted_mnist_tasks_from_datasets
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    ProbeEpochPoint,
    run_plasticity_probe_experiment,
)


def _make_points(accs: list[float], losses: list[float]) -> list[ProbeEpochPoint]:
    return [
        ProbeEpochPoint(
            epoch=idx,
            train_loss=losses[idx],
            train_accuracy=accs[idx],
            train_metric_mode="end_of_epoch_eval",
            online_train_loss=None if idx == 0 else losses[idx],
            online_train_accuracy=None if idx == 0 else accs[idx],
            test_loss=losses[idx],
            test_accuracy=accs[idx],
            train_duration_sec=0.0 if idx == 0 else 1.0,
            eval_duration_sec=0.5,
        )
        for idx in range(len(accs))
    ]


class TestPlasticityMetrics(unittest.TestCase):
    """Verify AUC, budget truncation, thresholds, paired stats, and sub-epoch probes."""

    def test_curve_metrics_exact_trapezoidal_auc_and_truncation(self) -> None:
        # Epochs 0..3: acc = [0.1, 0.7, 0.9, 1.0], loss = [2.0, 1.0, 0.5, 0.1]
        pts = _make_points([0.1, 0.7, 0.9, 1.0], [2.0, 1.0, 0.5, 0.1])

        full = compute_curve_metrics(pts, condition="exp", thresholds=(0.90, 0.95, 0.99))
        # Trapezoids on 0..3: (0.1+0.7)/2 + (0.7+0.9)/2 + (0.9+1.0)/2 = 0.4 + 0.8 + 0.95 = 2.15; /3
        self.assertEqual(full.budget_epochs, 3)
        self.assertAlmostEqual(full.auc_accuracy, 2.15 / 3.0, places=12)
        self.assertAlmostEqual(full.post_start_mean_accuracy, (0.7 + 0.9 + 1.0) / 3.0, places=12)
        self.assertAlmostEqual(full.learning_gain_acc, 0.9, places=12)
        self.assertAlmostEqual(full.learning_reduction_loss, 1.9, places=12)
        # Loss trapezoids: (2.0+1.0)/2 + (1.0+0.5)/2 + (0.5+0.1)/2 = 1.5 + 0.75 + 0.3 = 2.55; /3
        self.assertAlmostEqual(full.auc_loss, 2.55 / 3.0, places=12)
        self.assertEqual(full.epochs_to_thresholds, {"0.9": 2, "0.95": 3, "0.99": 3})

        # Truncate to B = 1: only epoch 0 -> epoch 1
        trunc_1 = compute_curve_metrics(pts, condition="exp", thresholds=(0.90,), max_epoch=1)
        self.assertEqual(trunc_1.budget_epochs, 1)
        self.assertAlmostEqual(trunc_1.auc_accuracy, (0.1 + 0.7) / 2.0, places=12)
        self.assertAlmostEqual(trunc_1.final_accuracy, 0.7, places=12)
        self.assertIsNone(trunc_1.epochs_to_thresholds["0.9"])

    def test_compare_probe_curves_and_threshold_reach_statuses(self) -> None:
        exp_pts = _make_points([0.2, 0.8, 0.92, 0.96], [2.5, 0.6, 0.3, 0.2])
        fresh_pts = _make_points([0.1, 0.6, 0.85, 0.91], [2.3, 1.0, 0.5, 0.35])

        comp = compare_probe_curves(exp_pts, fresh_pts, thresholds=(0.90, 0.95, 0.99))
        self.assertAlmostEqual(comp.initial_accuracy_gap_pp, 10.0, places=10)
        self.assertAlmostEqual(comp.epoch_1_accuracy_gap_pp, 20.0, places=10)
        self.assertAlmostEqual(comp.final_accuracy_gap_pp, 5.0, places=10)
        self.assertEqual(comp.threshold_reach_status["0.9"], "both_reached")
        self.assertEqual(comp.threshold_speed_diffs["0.9"], -1)  # exp epoch 2 - fresh epoch 3
        self.assertEqual(comp.threshold_reach_status["0.95"], "exp_only")
        self.assertIsNone(comp.threshold_speed_diffs["0.95"])
        self.assertEqual(comp.threshold_reach_status["0.99"], "neither_reached")
        self.assertIsNone(comp.threshold_speed_diffs["0.99"])

    def test_seed_aggregate_and_paired_statistics(self) -> None:
        single = summarize_across_seeds([0.95])
        self.assertEqual(single.n, 1)
        self.assertAlmostEqual(single.mean, 0.95, places=12)
        self.assertIsNone(single.std)
        self.assertIsNone(single.ci95_half_width)

        exp_vals = [0.980, 0.982, 0.978]
        fresh_vals = [0.976, 0.977, 0.975]
        paired = summarize_paired_differences(exp_vals, fresh_vals)
        # diffs = [0.004, 0.005, 0.003] -> mean = 0.004, std = 0.001, sem = 0.001/sqrt(3)
        self.assertEqual(paired.n, 3)
        self.assertAlmostEqual(paired.diff_stats.mean, 0.004, places=12)
        self.assertAlmostEqual(paired.diff_stats.std, 0.001, places=12)
        expected_sem = 0.001 / math.sqrt(3.0)
        self.assertAlmostEqual(paired.diff_stats.sem, expected_sem, places=12)
        self.assertAlmostEqual(paired.paired_t_statistic, 0.004 / expected_sem, places=12)
        self.assertIn("n < 5", paired.exploratory_only_note)

    def test_sub_epoch_probe_captures_steps_without_test_leakage(self) -> None:
        torch.manual_seed(0)
        tr_x = torch.randn(20, 1, 4, 4)
        tr_y = torch.randint(0, 3, (20,))
        te_x = torch.randn(12, 1, 4, 4)
        te_y = torch.randint(0, 3, (12,))
        tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=4, shuffle=False)
        te_loader = DataLoader(TensorDataset(te_x, te_y), batch_size=6, shuffle=False)

        model = BaselineMLP(input_dim=16, hidden_dim=8, output_dim=3)
        points, duration = evaluate_sub_epoch_probe(
            model,
            tr_loader,
            te_loader,
            learning_rate=0.1,
            eval_steps=(0, 2, 5),
            device=torch.device("cpu"),
        )
        self.assertGreater(duration, 0.0)
        self.assertEqual([p.step for p in points], [0, 2, 5])
        self.assertEqual([p.samples_seen for p in points], [0, 8, 20])
        for p in points:
            self.assertTrue(0.0 <= p.test_accuracy <= 1.0)
            self.assertTrue(np.isfinite(p.test_loss))

    def test_probe_stage_indices_subset_and_validation_errors(self) -> None:
        class _Dummy(torch.utils.data.Dataset):
            def __init__(self, n: int, seed: int) -> None:
                g = torch.Generator().manual_seed(seed)
                self.x = torch.randn(n, 1, 4, 4, generator=g)
                self.y = [i % 3 for i in range(n)]

            def __len__(self) -> int:
                return len(self.y)

            def __getitem__(self, idx: int):
                return self.x[idx], self.y[idx]

        tr, te = _Dummy(12, 1), _Dummy(6, 2)
        raw_seq = create_permuted_mnist_tasks_from_datasets(
            tr, te, PermutedMNISTConfig(num_tasks=3, seed=42)
        )
        tasks = [
            ContinualTask(
                t.task_id, t.task_index, t.train_dataset, t.test_dataset, (0, 1, 2), (1, 4, 4), t.transform_info
            )
            for t in raw_seq
        ]
        seq = TaskSequence(tasks, benchmark_name="Dummy")
        raw_probe = create_permuted_mnist_probe_task_from_datasets(
            tr,
            te,
            probe_seed=10042,
            excluded_hashes={t.transform_info["permutation_sha256"] for t in seq},
        )
        probe = ContinualTask(
            raw_probe.task_id, 0, raw_probe.train_dataset, raw_probe.test_dataset, (0, 1, 2), (1, 4, 4), raw_probe.transform_info
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = PlasticityProbeConfig(
                num_history_tasks=3,
                history_epochs_per_task=1,
                probe_epochs=1,
                batch_size=6,
                test_batch_size=6,
                hidden_dim=8,
                device="cpu",
                probe_stage_indices=(0, 2),
                checkpoint_dir=root / "ckpt",
                results_dir=root / "res",
            )
            res = run_plasticity_probe_experiment(seq, probe, cfg, verbose=False)
            self.assertEqual([c.stage_index for c in res.stage_comparisons], [0, 2])

        with self.assertRaises(ValueError):
            compute_curve_metrics(_make_points([0.1, 0.5], [2.0, 1.0]), max_epoch=5)
        with self.assertRaises(ValueError):
            PlasticityProbeConfig(probe_stage_indices=())
        with self.assertRaises(ValueError):
            summarize_paired_differences([0.1, 0.2], [0.1])


if __name__ == "__main__":
    unittest.main()
