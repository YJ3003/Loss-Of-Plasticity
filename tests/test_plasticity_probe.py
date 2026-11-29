"""Unit tests for Milestone 11: history-and-probe plasticity measurement protocol."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import Dataset

from research.datasets.permuted_mnist import (
    PermutedImageDataset,
    build_permuted_mnist_probe_task,
    create_permuted_mnist_probe_task_from_datasets,
    create_permuted_mnist_tasks_from_datasets,
    PermutedMNISTConfig,
)
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import get_git_reproducibility_info
from research.training.baseline import load_model_from_checkpoint
from research.training.continual import SequentialTrainingConfig, run_sequential_experiment
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    ProbeEpochPoint,
    compute_epochs_to_thresholds,
    run_plasticity_probe_experiment,
)


class _SyntheticBase(Dataset):
    def __init__(self, n_per_cls: int = 10, seed: int = 11) -> None:
        gen = torch.Generator().manual_seed(seed)
        imgs = []
        lbls = []
        for cls in range(3):
            x = torch.randn(n_per_cls, 1, 4, 4, generator=gen) * 0.2
            x[:, 0, cls, :] += 2.0
            imgs.append(x)
            lbls.extend([cls] * n_per_cls)
        self.images = torch.cat(imgs, dim=0)
        self.labels = lbls

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]


def _make_synthetic_history_and_probe(
    num_history: int = 3,
    history_seed: int = 42,
    probe_seed: int = 10042,
) -> tuple[TaskSequence, ContinualTask]:
    base_tr = _SyntheticBase(n_per_cls=10, seed=1)
    base_te = _SyntheticBase(n_per_cls=5, seed=2)
    raw_seq = create_permuted_mnist_tasks_from_datasets(
        base_tr,
        base_te,
        PermutedMNISTConfig(num_tasks=num_history, seed=history_seed),
    )
    # Trim class count to 3 matching synthetic labels.
    tasks = [
        ContinualTask(
            task_id=t.task_id,
            task_index=t.task_index,
            train_dataset=t.train_dataset,
            test_dataset=t.test_dataset,
            classes=(0, 1, 2),
            image_shape=(1, 4, 4),
            transform_info=t.transform_info,
            metadata=t.metadata,
            task_config=t.task_config,
        )
        for t in raw_seq
    ]
    history_seq = TaskSequence(tasks, benchmark_name="SyntheticPermutedHistory")

    history_hashes = {t.transform_info["permutation_sha256"] for t in history_seq}
    raw_probe = create_permuted_mnist_probe_task_from_datasets(
        base_tr,
        base_te,
        probe_seed=probe_seed,
        excluded_hashes=history_hashes,
        task_id="synthetic_probe",
    )
    probe_task = ContinualTask(
        task_id=raw_probe.task_id,
        task_index=0,
        train_dataset=raw_probe.train_dataset,
        test_dataset=raw_probe.test_dataset,
        classes=(0, 1, 2),
        image_shape=(1, 4, 4),
        transform_info=raw_probe.transform_info,
        metadata=raw_probe.metadata,
        task_config=raw_probe.task_config,
    )
    return history_seq, probe_task


class TestPlasticityProbeProtocol(unittest.TestCase):
    """Verify probe generation, isolation, curves, gains, gaps, and serialization."""

    def test_probe_task_generation_reproducible_and_distinct(self) -> None:
        base_tr = _SyntheticBase(n_per_cls=6, seed=3)
        base_te = _SyntheticBase(n_per_cls=4, seed=4)
        hist_seq = create_permuted_mnist_tasks_from_datasets(
            base_tr, base_te, PermutedMNISTConfig(num_tasks=4, seed=42)
        )

        probe_a = build_permuted_mnist_probe_task(hist_seq, probe_seed=10042)
        probe_b = build_permuted_mnist_probe_task(hist_seq, probe_seed=10042)
        probe_diff = build_permuted_mnist_probe_task(hist_seq, probe_seed=10043)

        self.assertTrue(
            torch.equal(probe_a.train_dataset.permutation, probe_b.train_dataset.permutation)
        )
        self.assertFalse(
            torch.equal(probe_a.train_dataset.permutation, probe_diff.train_dataset.permutation)
        )

        hist_hashes = {t.transform_info["permutation_sha256"] for t in hist_seq}
        self.assertNotIn(probe_a.transform_info["permutation_sha256"], hist_hashes)
        self.assertFalse(probe_a.transform_info["is_identity"])
        self.assertIs(probe_a.train_dataset.base_dataset, base_tr)
        self.assertIs(probe_a.test_dataset.base_dataset, base_te)

        # Labels remain unchanged.
        self.assertEqual(probe_a.test_dataset[0][1], base_te[0][1])

    def test_epochs_to_threshold_and_not_reached(self) -> None:
        pts = [
            ProbeEpochPoint(0, 1.1, 0.30, "end_of_epoch_eval", None, None, 1.1, 0.35, 0.0, 0.1),
            ProbeEpochPoint(1, 0.4, 0.90, "end_of_epoch_eval", 0.5, 0.85, 0.4, 0.91, 0.2, 0.1),
            ProbeEpochPoint(2, 0.2, 0.96, "end_of_epoch_eval", 0.2, 0.95, 0.2, 0.96, 0.2, 0.1),
        ]
        res = compute_epochs_to_thresholds(pts, (0.90, 0.95, 0.99))
        self.assertEqual(res["0.9"], 1)
        self.assertEqual(res["0.95"], 2)
        self.assertIsNone(res["0.99"])

    def test_probe_isolation_does_not_alter_history_or_checkpoints(self) -> None:
        hist_seq, probe_task = _make_synthetic_history_and_probe(num_history=3, history_seed=42)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Run pure sequential history (no probe) first as ground truth.
            seq_only_res = run_sequential_experiment(
                hist_seq,
                SequentialTrainingConfig(
                    num_tasks=3,
                    epochs_per_task=2,
                    batch_size=10,
                    test_batch_size=5,
                    learning_rate=0.1,
                    hidden_dim=12,
                    seed=42,
                    device="cpu",
                    checkpoint_dir=root / "seq_ckpt",
                    results_dir=root / "seq_res",
                ),
                experiment_prefix="seqonly",
            )

            probe_cfg = PlasticityProbeConfig(
                num_history_tasks=3,
                history_epochs_per_task=2,
                history_seed=42,
                probe_seed=10042,
                probe_epochs=3,
                fresh_init_seed=42,
                fresh_seed_mode="fixed",
                batch_size=10,
                test_batch_size=5,
                learning_rate=0.1,
                hidden_dim=12,
                device="cpu",
                accuracy_thresholds=(0.80, 0.95, 0.999),
                checkpoint_dir=root / "probe_ckpt",
                results_dir=root / "probe_res",
            )
            probe_res = run_plasticity_probe_experiment(
                hist_seq,
                probe_task,
                probe_cfg,
                experiment_prefix="m11test",
                verbose=False,
            )

            # History accuracy matrix must be bit-for-bit identical to unprobed run!
            self.assertEqual(
                probe_res.history_result.accuracy_matrix,
                seq_only_res.accuracy_matrix,
            )

            # Saved history checkpoints must match the unprobed history checkpoints exactly.
            for ckpt_seq, ckpt_probe in zip(
                seq_only_res.checkpoint_paths,
                probe_res.history_result.checkpoint_paths,
            ):
                m_seq, _ = load_model_from_checkpoint(ckpt_seq, device="cpu")
                m_prb, _ = load_model_from_checkpoint(ckpt_probe, device="cpu")
                for key in m_seq.state_dict():
                    self.assertTrue(torch.equal(m_seq.state_dict()[key], m_prb.state_dict()[key]))

            # Verify 3 stage comparisons, fixed 4-point curves (epochs 0..3), gains, and gaps.
            self.assertEqual(len(probe_res.stage_comparisons), 3)
            for idx, comp in enumerate(probe_res.stage_comparisons):
                self.assertEqual(comp.stage_index, idx)
                self.assertEqual(len(comp.experienced.epochs), 4)
                self.assertEqual(len(comp.fresh_reference.epochs), 4)
                self.assertAlmostEqual(
                    comp.experienced.learning_gain,
                    comp.experienced.final_test_accuracy - comp.experienced.initial_test_accuracy,
                    places=12,
                )
                self.assertAlmostEqual(
                    comp.final_accuracy_gap,
                    comp.experienced.final_test_accuracy - comp.fresh_reference.final_test_accuracy,
                    places=12,
                )
                # Fresh reference with fixed seed=42 produces identical curve across all 3 stages!
                self.assertEqual(
                    comp.fresh_reference.final_test_accuracy,
                    probe_res.stage_comparisons[0].fresh_reference.final_test_accuracy,
                )
                # 0.999 threshold should be None ("not_reached") when not met.
                if comp.fresh_reference.final_test_accuracy < 0.999:
                    self.assertIsNone(comp.fresh_reference.epochs_to_threshold["0.999"])

            # Verify JSON and CSV artifacts.
            res_dir = Path(probe_res.results_dir)
            raw = json.loads((res_dir / "raw_metrics.json").read_text(encoding="utf-8"))
            summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("git_reproducibility", raw)
            self.assertIn("plasticity_probe", raw)
            self.assertEqual(
                raw["plasticity_probe"]["probe_task_metadata"]["task_id"],
                "synthetic_probe",
            )
            self.assertEqual(len(summary["plasticity_probe"]["stage_comparisons"]), 3)

            with (res_dir / "probe_learning_curves.csv").open("r", encoding="utf-8") as f:
                curve_rows = list(csv.DictReader(f))
            # 3 stages * 2 conditions * 4 epochs (0..3) = 24 rows
            self.assertEqual(len(curve_rows), 24)

            with (res_dir / "probe_stage_comparison.csv").open("r", encoding="utf-8") as f:
                comp_rows = list(csv.DictReader(f))
            self.assertEqual(len(comp_rows), 3)

    def test_validation_and_failed_run_preservation(self) -> None:
        from unittest.mock import patch

        hist_seq, probe_task = _make_synthetic_history_and_probe(num_history=2)

        # Probe task inside history sequence must be rejected.
        bad_probe = ContinualTask(
            task_id=hist_seq[0].task_id,
            task_index=0,
            train_dataset=probe_task.train_dataset,
            test_dataset=probe_task.test_dataset,
            classes=(0, 1, 2),
            image_shape=(1, 4, 4),
            transform_info=probe_task.transform_info,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = PlasticityProbeConfig(
                num_history_tasks=2,
                history_epochs_per_task=1,
                probe_epochs=1,
                hidden_dim=8,
                device="cpu",
                checkpoint_dir=root / "ckpt",
                results_dir=root / "res",
            )
            with self.assertRaises(ValueError):
                run_plasticity_probe_experiment(hist_seq, bad_probe, cfg, verbose=False)

            # Simulate mid-run failure during probe training and verify raw_metrics.json preservation.
            with patch(
                "research.training.plasticity_probe.train_probe_condition",
                side_effect=RuntimeError("simulated probe failure"),
            ):
                with self.assertRaises(RuntimeError):
                    run_plasticity_probe_experiment(
                        hist_seq, probe_task, cfg, experiment_prefix="failm11", verbose=False
                    )
            failed_dirs = [p for p in (root / "res").iterdir() if p.name.startswith("failm11_")]
            self.assertEqual(len(failed_dirs), 1)
            failed_raw = json.loads((failed_dirs[0] / "raw_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_raw["status"], "failed")
            self.assertIn("probe_error", failed_raw)
            self.assertIn("git_reproducibility", failed_raw)

            with self.assertRaises(ValueError):
                PlasticityProbeConfig(probe_epochs=0)
            with self.assertRaises(ValueError):
                PlasticityProbeConfig(fresh_seed_mode="bad")
            with self.assertRaises(ValueError):
                PlasticityProbeConfig(accuracy_thresholds=(1.5,))

        # Git helper returns expected keys regardless of repo status.
        git_info = get_git_reproducibility_info()
        self.assertIn("commit_hash", git_info)
        self.assertIn("working_tree_clean", git_info)
        self.assertIn("changes_present_at_launch", git_info)


if __name__ == "__main__":
    unittest.main()
