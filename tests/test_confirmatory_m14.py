"""Unit tests for Milestone 14: decoupled seeding, pairing, stats, and neuron diagnostics."""

import math
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import Dataset

from experiments.milestone_14 import derive_replicate_seed_plan
from research.analysis.neuron_diagnostics import (
    compute_parameter_and_similarity_diagnostics,
)
from research.analysis.plasticity_metrics import (
    compute_pearson_and_spearman,
    deterministic_bootstrap_mean_ci,
    exact_paired_sign_flip_test,
    run_confirmatory_paired_analysis,
    student_t_two_sided_pvalue,
)
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    create_permuted_mnist_probe_task_from_datasets,
    create_permuted_mnist_tasks_from_datasets,
)
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.training.continual import SequentialTrainingConfig, run_sequential_experiment
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    run_plasticity_probe_experiment,
)


class _TinySynthBase(Dataset):
    def __init__(self, n_per_cls: int = 8, seed: int = 21) -> None:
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


def _make_tiny_seq_and_probe(perm_seed: int, probe_perm_seed: int) -> tuple[TaskSequence, ContinualTask]:
    base_tr = _TinySynthBase(n_per_cls=8, seed=1)
    base_te = _TinySynthBase(n_per_cls=4, seed=2)
    raw_seq = create_permuted_mnist_tasks_from_datasets(
        base_tr, base_te, PermutedMNISTConfig(num_tasks=2, seed=perm_seed)
    )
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
    seq = TaskSequence(tasks, benchmark_name="TinyPermuted")
    hashes = {t.transform_info["permutation_sha256"] for t in seq}
    raw_probe = create_permuted_mnist_probe_task_from_datasets(
        base_tr, base_te, probe_seed=probe_perm_seed, excluded_hashes=hashes
    )
    probe = ContinualTask(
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
    return seq, probe


class TestConfirmatoryM14(unittest.TestCase):
    """Verify M14 decoupled seeding, pairing isolation, stats, and neuron diagnostics."""

    def test_seed_plan_deterministic_distinct_and_disjoint_from_prior(self) -> None:
        plan_a = derive_replicate_seed_plan(num_replicates=5, master_seed=14000)
        plan_b = derive_replicate_seed_plan(num_replicates=5, master_seed=14000)
        self.assertEqual(plan_a, plan_b)
        self.assertEqual(len(plan_a), 5)

        reserved = {42, 43, 44, 10042, 20042}
        all_vals = []
        for spec in plan_a:
            vals = [
                spec.history_model_init_seed,
                spec.history_perm_seed,
                spec.history_data_order_seed,
                spec.probe_perm_seed,
                spec.probe_shuffle_seed,
                spec.fresh_init_seed,
            ]
            for v in vals:
                self.assertNotIn(v, reserved)
                all_vals.append(v)
        self.assertEqual(len(set(all_vals)), len(all_vals))

    def test_decoupled_model_init_data_order_and_probe_shuffle_seeds(self) -> None:
        seq, probe = _make_tiny_seq_and_probe(perm_seed=101, probe_perm_seed=202)
        with tempfile.TemporaryDirectory() as tmpdir:
            res_init_a = run_sequential_experiment(
                seq,
                SequentialTrainingConfig(
                    num_tasks=2,
                    epochs_per_task=1,
                    batch_size=8,
                    hidden_dim=12,
                    seed=1000,
                    model_init_seed=111,
                    data_order_seed=333,
                    device="cpu",
                    checkpoint_dir=tmpdir,
                    results_dir=tmpdir,
                ),
                experiment_prefix="t_init_a",
            )
            res_init_b = run_sequential_experiment(
                seq,
                SequentialTrainingConfig(
                    num_tasks=2,
                    epochs_per_task=1,
                    batch_size=8,
                    hidden_dim=12,
                    seed=1000,
                    model_init_seed=222,
                    data_order_seed=333,
                    device="cpu",
                    checkpoint_dir=tmpdir,
                    results_dir=tmpdir,
                ),
                experiment_prefix="t_init_b",
            )
            self.assertNotEqual(res_init_a.accuracy_matrix, res_init_b.accuracy_matrix)

            probe_res = run_plasticity_probe_experiment(
                history_sequence=seq,
                probe_task=probe,
                config=PlasticityProbeConfig(
                    num_history_tasks=2,
                    history_epochs_per_task=1,
                    history_seed=1000,
                    history_model_init_seed=111,
                    history_perm_seed=101,
                    history_data_order_seed=333,
                    probe_seed=202,
                    probe_shuffle_seed=444,
                    probe_epochs=2,
                    fresh_init_seed=555,
                    batch_size=8,
                    hidden_dim=12,
                    optimizer_name="adam",
                    learning_rate=0.001,
                    device="cpu",
                    probe_stage_indices=(0, 1),
                    data_dir=tmpdir,
                    checkpoint_dir=tmpdir,
                    results_dir=tmpdir,
                ),
                experiment_prefix="t_decoupled_probe",
                verbose=False,
            )
            # Same probe shuffle seed and independent fresh seed yield distinct init Acc/Loss.
            c0 = probe_res.stage_comparisons[0]
            c1 = probe_res.stage_comparisons[1]
            self.assertEqual(c0.fresh_reference.init_seed, 555)
            self.assertEqual(
                c0.fresh_reference.initial_test_accuracy,
                c1.fresh_reference.initial_test_accuracy,
            )
            self.assertNotEqual(
                c0.experienced.initial_test_loss, c0.fresh_reference.initial_test_loss
            )

    def test_confirmatory_statistics_exactness(self) -> None:
        self.assertAlmostEqual(student_t_two_sided_pvalue(0.0, df=4), 1.0, places=10)
        self.assertAlmostEqual(student_t_two_sided_pvalue(2.7764451052, df=4), 0.05, places=6)

        exp = [94.0, 93.5, 94.2, 93.8, 93.9]
        fresh = [96.0, 95.8, 96.1, 95.9, 96.2]
        res = run_confirmatory_paired_analysis(exp, fresh, bootstrap_resamples=2000, bootstrap_seed=77)
        self.assertEqual(res.n, 5)
        self.assertEqual(res.negative_count, 5)
        self.assertEqual(res.positive_count, 0)
        self.assertLess(res.diff_stats.mean, -1.5)
        self.assertIsNotNone(res.paired_t_pvalue)
        self.assertLess(res.paired_t_pvalue, 0.001)
        # All 5 diffs negative -> only (1,1,1,1,1) and (-1,-1,-1,-1,-1) match abs mean => 2/32 = 0.0625.
        self.assertIsNotNone(res.sign_flip_test)
        self.assertAlmostEqual(res.sign_flip_test.two_sided_pvalue, 2.0 / 32.0, places=12)

        boot_again = deterministic_bootstrap_mean_ci(
            np.array(exp) - np.array(fresh), n_resamples=2000, seed=77
        )
        self.assertAlmostEqual(res.bootstrap_ci.ci95_lower, boot_again.ci95_lower, places=12)

        # Correlation helper sanity
        corr = compute_pearson_and_spearman([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
        self.assertAlmostEqual(corr["pearson_r"], 1.0, places=10)
        self.assertAlmostEqual(corr["spearman_rho"], 1.0, places=10)

    def test_parameter_and_similarity_diagnostics_read_only(self) -> None:
        torch.manual_seed(9)
        model = BaselineMLP(input_dim=16, hidden_dim=6, output_dim=3)
        before = {k: v.clone() for k, v in model.state_dict().items()}

        # Row-varying synthetic activations with neuron 0 dead, neuron 1 weakly active (1/20 = 0.05).
        rng = np.random.default_rng(123)
        A = np.maximum(0.0, rng.normal(loc=0.5, scale=0.3, size=(20, 6)))
        A[:, 0] = 0.0
        A[:, 1] = 0.0
        A[0, 1] = 1.0

        diag = compute_parameter_and_similarity_diagnostics(
            model, A, dormancy_thresholds=(0.0, 0.01, 0.05)
        )
        self.assertEqual(diag.num_hidden_neurons, 6)
        self.assertEqual(diag.dormancy_by_threshold["0"]["dormant_count"], 1)
        self.assertEqual(diag.dormancy_by_threshold["0.01"]["dormant_count"], 1)
        self.assertEqual(diag.dormancy_by_threshold["0.05"]["dormant_count"], 2)
        self.assertEqual(diag.zero_norm_neuron_count, 1)
        self.assertEqual(diag.constant_neuron_count, 1)
        self.assertGreater(diag.activation_effective_rank, 1.0)
        self.assertAlmostEqual(
            diag.input_weight_norm_stats["mean"],
            float(np.mean(np.linalg.norm(model.fc1.weight.detach().numpy(), axis=1))),
            places=6,
        )
        for p in model.parameters():
            self.assertIsNone(p.grad)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))
