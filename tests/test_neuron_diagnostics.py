"""Unit tests for Milestone 10: observational neuron activity diagnostics."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.milestone_10 import run_milestone_10_pipeline
from research.analysis.neuron_diagnostics import (
    DiagnosticConfig,
    collect_hidden_activations,
    compute_neuron_diagnostics,
    evaluate_model_diagnostics_on_dataset,
    sample_diagnostic_indices,
    save_diagnostics_csv,
    save_diagnostics_summary_json,
)
from research.datasets.permuted_mnist import PermutedImageDataset, generate_task_permutation
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.training.continual import SequentialTrainingConfig


class _SyntheticDiagnosticBase(torch.utils.data.Dataset):
    def __init__(self, n_per_cls: int = 8, seed: int = 9) -> None:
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


def _build_synthetic_sequence(num_tasks: int = 2) -> TaskSequence:
    base_tr = _SyntheticDiagnosticBase(n_per_cls=8, seed=1)
    base_te = _SyntheticDiagnosticBase(n_per_cls=5, seed=2)
    seen: set[str] = set()
    tasks = []
    for t in range(num_tasks):
        perm, digest, fixed = generate_task_permutation(16, seed=42, task_index=t, seen_hashes=seen)
        seen.add(digest)
        tasks.append(
            ContinualTask(
                task_id=f"diag_task_{t:02d}",
                task_index=t,
                train_dataset=PermutedImageDataset(base_tr, perm),
                test_dataset=PermutedImageDataset(base_te, perm),
                classes=(0, 1, 2),
                image_shape=(1, 4, 4),
                transform_info={"permutation_sha256": digest, "fixed_points": fixed},
            )
        )
    return TaskSequence(tasks, benchmark_name="SyntheticDiag")


class TestNeuronDiagnostics(unittest.TestCase):
    """Verify activation extraction, metrics, dormancy, state preservation, and integration."""

    def test_activation_extraction_matches_manual_relu_and_preserves_state(self) -> None:
        torch.manual_seed(7)
        model = BaselineMLP(input_dim=16, hidden_dim=8, output_dim=3)
        x = torch.randn(10, 1, 4, 4)
        y = torch.randint(0, 3, (10,))
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

        before_params = {k: v.clone() for k, v in model.state_dict().items()}

        # Check both initial train() mode and eval() mode are faithfully restored.
        for start_training in (True, False):
            model.train(start_training)
            acts, duration = collect_hidden_activations(model, loader, torch.device("cpu"))
            self.assertEqual(model.training, start_training)
            self.assertGreaterEqual(duration, 0.0)
            self.assertEqual(acts.shape, (10, 8))

            with torch.no_grad():
                expected = torch.relu(model.fc1(model.flatten(x))).numpy()
            np.testing.assert_allclose(acts, expected, rtol=1e-6, atol=1e-6)

            for p in model.parameters():
                self.assertIsNone(p.grad)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(before_params[k], v))

    def test_per_neuron_and_layer_metrics_zero_and_constant_cases(self) -> None:
        # 4 samples x 4 neurons:
        # n0: all zero -> rate=0.0, dormant (<=0.01)
        # n1: positive constant 0.25 -> rate=1.0, std=0.0, not dormant
        # n2: [0.0, 0.0, 0.0, 2.0] -> rate=0.25, mean=0.5, nonzero_count=1
        # n3: [0.0, 1.0, 2.0, 3.0] -> rate=0.75, mean=1.5, median=1.5, max=3.0
        A = np.array(
            [
                [0.0, 0.25, 0.0, 0.0],
                [0.0, 0.25, 0.0, 1.0],
                [0.0, 0.25, 0.0, 2.0],
                [0.0, 0.25, 2.0, 3.0],
            ],
            dtype=np.float64,
        )

        per_neuron, layer = compute_neuron_diagnostics(A, dormancy_threshold=0.01)
        self.assertEqual([n.neuron_index for n in per_neuron], [0, 1, 2, 3])

        # Neuron 0 (all zeros)
        n0 = per_neuron[0]
        self.assertEqual(n0.mean_activation, 0.0)
        self.assertEqual(n0.std_activation, 0.0)
        self.assertEqual(n0.activation_rate, 0.0)
        self.assertTrue(n0.is_dormant)
        self.assertEqual(n0.nonzero_count, 0)

        # Neuron 1 (constant 0.25)
        n1 = per_neuron[1]
        self.assertAlmostEqual(n1.mean_activation, 0.25, places=12)
        self.assertEqual(n1.std_activation, 0.0)
        self.assertEqual(n1.activation_rate, 1.0)
        self.assertFalse(n1.is_dormant)
        self.assertEqual(n1.nonzero_count, 4)

        # Neuron 2
        n2 = per_neuron[2]
        self.assertAlmostEqual(n2.mean_activation, 0.5, places=12)
        self.assertAlmostEqual(n2.std_activation, float(np.std(A[:, 2], ddof=0)), places=12)
        self.assertAlmostEqual(n2.activation_rate, 0.25, places=12)
        self.assertFalse(n2.is_dormant)
        self.assertEqual(n2.nonzero_count, 1)
        self.assertEqual(n2.min_activation, 0.0)
        self.assertEqual(n2.median_activation, 0.0)
        self.assertEqual(n2.max_activation, 2.0)

        # Neuron 3
        n3 = per_neuron[3]
        self.assertAlmostEqual(n3.mean_activation, 1.5, places=12)
        self.assertAlmostEqual(n3.median_activation, 1.5, places=12)
        self.assertEqual(n3.activation_rate, 0.75)

        # Layer aggregate metrics at threshold=0.01
        self.assertEqual(layer.num_hidden_neurons, 4)
        self.assertEqual(layer.num_samples, 4)
        self.assertEqual(layer.dormant_neuron_count, 1)
        self.assertAlmostEqual(layer.dormant_neuron_percentage, 25.0, places=12)
        self.assertAlmostEqual(layer.mean_activation_rate, 0.5, places=12)
        self.assertAlmostEqual(layer.median_activation_rate, 0.5, places=12)
        self.assertAlmostEqual(layer.mean_neuron_activation, 0.5625, places=12)

        # Configurable threshold: at 0.25, Neuron 2 (rate == 0.25) becomes dormant too!
        per_neuron_strict, layer_strict = compute_neuron_diagnostics(A, dormancy_threshold=0.25)
        self.assertTrue(per_neuron_strict[2].is_dormant)
        self.assertEqual(layer_strict.dormant_neuron_count, 2)
        self.assertAlmostEqual(layer_strict.dormant_neuron_percentage, 50.0, places=12)

    def test_deterministic_sampling_and_task_specific_transformations(self) -> None:
        idx_a = sample_diagnostic_indices(dataset_size=100, sample_size=25, seed=42, task_index=0)
        idx_b = sample_diagnostic_indices(dataset_size=100, sample_size=25, seed=42, task_index=0)
        idx_capped = sample_diagnostic_indices(dataset_size=10, sample_size=1000, seed=42, task_index=1)

        np.testing.assert_array_equal(idx_a, idx_b)
        self.assertEqual(len(idx_a), 25)
        self.assertEqual(len(np.unique(idx_a)), 25)
        self.assertTrue(np.all(np.diff(idx_a) > 0))  # sorted unique indices
        np.testing.assert_array_equal(idx_capped, np.arange(10))

        # Task 0 vs Task 1 (permuted) produce distinct activation matrices on the same model.
        seq = _build_synthetic_sequence(num_tasks=2)
        model = BaselineMLP(input_dim=16, hidden_dim=8, output_dim=3)
        cfg = DiagnosticConfig(sample_size=10, sampling_seed=42, save_activation_matrices=False)
        sample_idx = sample_diagnostic_indices(len(seq[0].test_dataset), 10, seed=42, task_index=0)

        d0 = evaluate_model_diagnostics_on_dataset(
            model,
            seq[0].test_dataset,
            sample_indices=sample_idx,
            device=torch.device("cpu"),
            config=cfg,
            experiment_id="exp_test",
            training_stage=0,
            stage_task_id=seq[0].task_id,
            eval_task_index=0,
            eval_task_id=seq[0].task_id,
            eval_relation="current",
        )
        d1 = evaluate_model_diagnostics_on_dataset(
            model,
            seq[1].test_dataset,
            sample_indices=sample_idx,
            device=torch.device("cpu"),
            config=cfg,
            experiment_id="exp_test",
            training_stage=0,
            stage_task_id=seq[0].task_id,
            eval_task_index=1,
            eval_task_id=seq[1].task_id,
            eval_relation="future",
        )
        rates_0 = [n.activation_rate for n in d0.per_neuron]
        rates_1 = [n.activation_rate for n in d1.per_neuron]
        self.assertNotEqual(rates_0, rates_1)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DiagnosticConfig(sample_size=0)
        with self.assertRaises(ValueError):
            DiagnosticConfig(dormancy_threshold=-0.1)
        with self.assertRaises(ValueError):
            DiagnosticConfig(dormancy_threshold=1.5)
        with self.assertRaises(ValueError):
            DiagnosticConfig(dormancy_threshold=True)
        with self.assertRaises(ValueError):
            compute_neuron_diagnostics(np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            compute_neuron_diagnostics(np.empty((0, 4)))
        with self.assertRaises(ValueError):
            compute_neuron_diagnostics(np.array([[1.0, np.nan], [0.0, 1.0]]))

    def test_serialization_and_sequential_pipeline_integration(self) -> None:
        seq = _build_synthetic_sequence(num_tasks=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_cfg = SequentialTrainingConfig(
                num_tasks=2,
                epochs_per_task=2,
                batch_size=8,
                test_batch_size=8,
                learning_rate=0.1,
                hidden_dim=12,
                seed=42,
                device="cpu",
                checkpoint_dir=root / "checkpoints",
                results_dir=root / "results",
            )
            diag_cfg = DiagnosticConfig(
                sample_size=10,
                sampling_seed=42,
                dormancy_threshold=0.01,
                batch_size=5,
                save_activation_matrices=True,
            )

            result, diagnostics, total_diag_sec = run_milestone_10_pipeline(
                task_sequence=seq,
                train_config=train_cfg,
                diag_config=diag_cfg,
                experiment_prefix="m10test",
                verbose=False,
            )
            self.assertEqual(result.status, "completed")
            self.assertEqual(len(diagnostics), 4)  # 2 stages x 2 eval tasks
            self.assertGreaterEqual(total_diag_sec, 0.0)

            res_dir = Path(result.results_dir)
            csv_path = res_dir / "diagnostics" / "neuron_metrics.csv"
            summary_json_path = res_dir / "diagnostics" / "layer_summaries.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(summary_json_path.exists())

            with csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            # 4 stage-task pairs x 12 hidden neurons = 48 rows
            self.assertEqual(len(rows), 48)
            self.assertEqual(rows[0]["experiment_id"], result.experiment_id)
            self.assertEqual(rows[0]["neuron_index"], "0")

            layer_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(layer_summary["stage_task_summaries"]), 4)

            # Verify .npz activation matrix dimensions and sample_indices mapping.
            act_file = res_dir / "diagnostics" / "activations" / "stage_00_eval_00.npz"
            self.assertTrue(act_file.exists())
            loaded = np.load(act_file)
            self.assertEqual(loaded["activations"].shape, (10, 12))
            self.assertEqual(loaded["sample_indices"].shape, (10,))

            # Standalone serialization helpers also work directly.
            save_diagnostics_csv(root / "extra.csv", diagnostics[:1])
            save_diagnostics_summary_json(
                root / "extra.json",
                experiment_id="manual",
                config=diag_cfg,
                sampling_metadata={},
                diagnostics_records=diagnostics[:1],
                total_diagnostic_time_sec=0.01,
            )


if __name__ == "__main__":
    unittest.main()
