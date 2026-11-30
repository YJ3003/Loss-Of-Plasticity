"""Offline tests for Milestone 15 neuron selection, recycling, Adam state, and stats."""

import json
import math
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from experiments.milestone_15 import (
    M15ReplicatePlan,
    compute_m15_statistical_analysis,
    derive_m15_seed_tuple,
    load_m14_cohort_plans,
    run_single_m15_replicate,
    write_m15_bundle,
)
from experiments.milestone_14 import derive_replicate_seed_plan
from research.datasets.permuted_mnist import PermutedMNISTConfig, create_permuted_mnist_tasks_from_datasets
from research.models.mlp import BaselineMLP
from research.reproducibility import set_seed
from research.training.neuron_recycling import (
    collect_historical_selection_activations,
    reset_adam_optimizer_state_for_neurons,
    reset_hidden_neurons,
    select_dormant_neurons,
    select_random_neurons,
    select_similarity_neurons,
    sha256_file,
)


def _make_fake_mnist_bundle(num_train: int = 120, num_test: int = 60, seed: int = 7) -> Any:
    class _Bundle:
        pass

    gen = torch.Generator().manual_seed(seed)
    tr_x = torch.randn(num_train, 1, 28, 28, generator=gen)
    tr_y = torch.arange(num_train) % 10
    te_x = torch.randn(num_test, 1, 28, 28, generator=gen)
    te_y = torch.arange(num_test) % 10
    bundle = _Bundle()
    bundle.train_dataset = TensorDataset(tr_x, tr_y)
    bundle.test_dataset = TensorDataset(te_x, te_y)
    return bundle


class TestNeuronRecyclingM15(unittest.TestCase):
    def test_random_selection_reproducible_and_budget_exact(self) -> None:
        r1 = select_random_neurons(hidden_dim=256, budget=26, seed=12345)
        r2 = select_random_neurons(hidden_dim=256, budget=26, seed=12345)
        r3 = select_random_neurons(hidden_dim=256, budget=26, seed=54321)
        self.assertEqual(r1.selected_indices, r2.selected_indices)
        self.assertEqual(r1.selected_count, 26)
        self.assertEqual(len(set(r1.selected_indices)), 26)
        self.assertNotEqual(r1.selected_indices, r3.selected_indices)

    def test_dormancy_selection_strict_no_relaxation_and_budget_cap(self) -> None:
        # 6 neurons: neuron 0 = 0%, neuron 2 = 1%, neurons 1,3,4,5 >= 50%.
        acts = np.ones((100, 6), dtype=np.float64)
        acts[:, 0] = 0.0
        acts[:, 2] = 0.0
        acts[0, 2] = 2.0  # 1 / 100 = 0.01 -> eligible

        # Requested budget = 4, but only 2 neurons satisfy <= 0.01 -> no relaxation!
        res = select_dormant_neurons(acts, budget=4, dormancy_threshold=0.01)
        self.assertEqual(res.eligible_count, 2)
        self.assertEqual(res.selected_count, 2)
        self.assertEqual(res.budget_shortfall, 2)
        self.assertEqual(res.selected_indices, (0, 2))

        # When 4 are eligible and budget=2, selects lowest-rate 2 sorted ascending.
        acts[:, 4] = 0.0  # rate 0.0
        acts[:, 5] = 0.0  # rate 0.0
        acts[0, 4] = 0.5  # rate 0.01, smaller mean than neuron 2
        res_capped = select_dormant_neurons(acts, budget=2, dormancy_threshold=0.01)
        self.assertEqual(res_capped.eligible_count, 4)
        self.assertEqual(res_capped.selected_count, 2)
        self.assertEqual(res_capped.budget_shortfall, 0)
        self.assertEqual(res_capped.selected_indices, (0, 5))

    def test_similarity_selection_top_k_and_undefined_constant_handling(self) -> None:
        rng = np.random.default_rng(99)
        base = rng.normal(size=(80, 1))
        alt = rng.normal(size=(80, 1))
        # Neurons:
        # 0: constant zero (all-NaN correlations) -> must be excluded (score None)
        # 1, 2, 3: strongly correlated with base
        # 4, 5: weakly / uncorrelated (alt + independent noise)
        n1 = 2.0 + base + 0.01 * rng.normal(size=(80, 1))
        n2 = 2.0 + base + 0.02 * rng.normal(size=(80, 1))
        n3 = 2.0 - base + 0.02 * rng.normal(size=(80, 1))  # |r| ~ 1 with 1,2 too
        n4 = 2.0 + alt
        n5 = 2.0 + rng.normal(size=(80, 1))
        acts = np.hstack([np.zeros((80, 1)), n1, n2, n3, n4, n5])

        res = select_similarity_neurons(acts, budget=3, top_k=2)
        self.assertEqual(res.undefined_neuron_count, 1)
        self.assertEqual(res.constant_neuron_indices, (0,))
        self.assertIsNone(res.per_neuron_scores[0])
        self.assertEqual(res.selected_indices, (1, 2, 3))
        self.assertGreater(res.undefined_pair_count, 0)

    def test_historical_selection_data_isolation_from_test_and_future(self) -> None:
        bundle = _make_fake_mnist_bundle(num_train=40, num_test=40, seed=11)
        seq = create_permuted_mnist_tasks_from_datasets(
            bundle.train_dataset,
            bundle.test_dataset,
            PermutedMNISTConfig(num_tasks=4, seed=901, normalize=False),
        )
        # Corrupt all test tensors with NaN so any accidental test_dataset access raises/fails.
        bad_test_x = torch.full((40, 1, 28, 28), float("nan"))
        seq_bad_test = create_permuted_mnist_tasks_from_datasets(
            bundle.train_dataset,
            TensorDataset(bad_test_x, torch.zeros(40, dtype=torch.long)),
            PermutedMNISTConfig(num_tasks=4, seed=901, normalize=False),
        )
        model = BaselineMLP(input_dim=784, hidden_dim=16, output_dim=10)
        sel_data = collect_historical_selection_activations(
            model,
            seq_bad_test,
            samples_per_task=10,
            sampling_seed=15001,
            batch_size=8,
            device="cpu",
            max_task_index=2,  # excludes future task_03
        )
        self.assertEqual(sel_data.num_samples, 30)  # tasks 0, 1, 2 x 10
        self.assertEqual(len(sel_data.task_ids), 3)
        self.assertEqual(sel_data.task_ids[-1], "permuted_mnist_task_02")
        self.assertTrue(np.all(np.isfinite(sel_data.activations)))

        # Reject shared train/test dataset object.
        same_ds = bundle.train_dataset
        seq_shared = create_permuted_mnist_tasks_from_datasets(
            same_ds,
            same_ds,
            PermutedMNISTConfig(num_tasks=2, seed=902, normalize=False),
        )
        # Underlying base datasets are identical objects.
        for t in seq_shared:
            t_shared_wrap = type(t)(
                task_id=t.task_id,
                task_index=t.task_index,
                train_dataset=same_ds,
                test_dataset=same_ds,
                classes=t.classes,
                image_shape=t.image_shape,
                transform_info=t.transform_info,
                metadata=t.metadata,
                task_config=t.task_config,
            )
            with self.assertRaises(ValueError):
                collect_historical_selection_activations(
                    model,
                    type(seq_shared)(tasks=[t_shared_wrap], benchmark_name="test"),
                    samples_per_task=5,
                )

    def test_parameter_and_adam_optimizer_state_slice_isolation(self) -> None:
        set_seed(123, deterministic=True, device="cpu")
        model = BaselineMLP(input_dim=20, hidden_dim=8, output_dim=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)

        # Verify empty-state reset works cleanly at probe start.
        empty_audit = reset_adam_optimizer_state_for_neurons(opt, model, [1, 5])
        self.assertFalse(empty_audit.preexisting_state)
        self.assertTrue(empty_audit.unrelated_moments_unchanged)

        # Populate Adam moment buffers with a real gradient step.
        x = torch.randn(6, 20)
        y = torch.tensor([0, 1, 2, 3, 0, 1])
        loss = torch.nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        opt.step()

        selected = (1, 5)
        keep = [0, 2, 3, 4, 6, 7]

        w1_before = model.fc1.weight.detach().clone()
        b1_before = model.fc1.bias.detach().clone()
        w2_before = model.fc2.weight.detach().clone()
        b2_before = model.fc2.bias.detach().clone()

        opt_w1_m_keep = opt.state[model.fc1.weight]["exp_avg"][keep, :].clone()
        opt_w1_v_keep = opt.state[model.fc1.weight]["exp_avg_sq"][keep, :].clone()
        opt_b1_m_keep = opt.state[model.fc1.bias]["exp_avg"][keep].clone()
        opt_w2_m_keep = opt.state[model.fc2.weight]["exp_avg"][:, keep].clone()
        opt_b2_m_before = opt.state[model.fc2.bias]["exp_avg"].clone()
        step_before = float(opt.state[model.fc1.weight]["step"].item())

        p_audit = reset_hidden_neurons(model, selected, seed=777)
        o_audit = reset_adam_optimizer_state_for_neurons(opt, model, selected)

        # Verify parameter isolation.
        self.assertEqual(p_audit.num_recycled_neurons, 2)
        self.assertEqual(p_audit.total_modified_parameters, 2 * 20 + 2 + 2 * 4)
        self.assertTrue(p_audit.unrelated_fc1_weight_unchanged)
        self.assertTrue(p_audit.unrelated_fc1_bias_unchanged)
        self.assertTrue(p_audit.unrelated_fc2_weight_unchanged)
        self.assertTrue(p_audit.fc2_bias_unchanged)
        self.assertTrue(torch.equal(model.fc1.weight[keep, :], w1_before[keep, :]))
        self.assertTrue(torch.equal(model.fc1.bias[keep], b1_before[keep]))
        self.assertTrue(torch.equal(model.fc2.weight[:, keep], w2_before[:, keep]))
        self.assertTrue(torch.equal(model.fc2.bias, b2_before))
        self.assertFalse(torch.equal(model.fc1.weight[list(selected), :], w1_before[list(selected), :]))
        self.assertFalse(torch.equal(model.fc2.weight[:, list(selected)], w2_before[:, list(selected)]))

        # Verify Kaiming-uniform scaling bounds on reset slices.
        self.assertLessEqual(
            float(model.fc1.weight[list(selected), :].abs().max().item()),
            1.0 / math.sqrt(20) + 1e-6,
        )
        self.assertLessEqual(
            float(model.fc2.weight[:, list(selected)].abs().max().item()),
            1.0 / math.sqrt(8) + 1e-6,
        )

        # Verify Adam moment slice isolation & step counter preservation.
        self.assertTrue(o_audit.preexisting_state)
        self.assertTrue(o_audit.unrelated_moments_unchanged)
        self.assertTrue(o_audit.fc2_bias_state_unchanged)
        self.assertTrue(o_audit.selected_moments_zeroed)
        self.assertTrue(torch.all(opt.state[model.fc1.weight]["exp_avg"][list(selected), :] == 0.0))
        self.assertTrue(torch.all(opt.state[model.fc1.weight]["exp_avg_sq"][list(selected), :] == 0.0))
        self.assertTrue(torch.all(opt.state[model.fc1.bias]["exp_avg"][list(selected)] == 0.0))
        self.assertTrue(torch.all(opt.state[model.fc2.weight]["exp_avg"][:, list(selected)] == 0.0))
        self.assertTrue(torch.equal(opt.state[model.fc1.weight]["exp_avg"][keep, :], opt_w1_m_keep))
        self.assertTrue(torch.equal(opt.state[model.fc1.weight]["exp_avg_sq"][keep, :], opt_w1_v_keep))
        self.assertTrue(torch.equal(opt.state[model.fc1.bias]["exp_avg"][keep], opt_b1_m_keep))
        self.assertTrue(torch.equal(opt.state[model.fc2.weight]["exp_avg"][:, keep], opt_w2_m_keep))
        self.assertTrue(torch.equal(opt.state[model.fc2.bias]["exp_avg"], opt_b2_m_before))
        self.assertEqual(float(opt.state[model.fc1.weight]["step"].item()), step_before)

    def test_m15_seed_plan_disjoint_from_m14_and_m9_to_m13(self) -> None:
        m14 = derive_replicate_seed_plan(num_replicates=5)
        prior = {42, 43, 44, 10042, 20042}
        for sp in m14:
            prior.update(
                [
                    sp.history_model_init_seed,
                    sp.history_perm_seed,
                    sp.history_data_order_seed,
                    sp.probe_perm_seed,
                    sp.probe_shuffle_seed,
                    sp.fresh_init_seed,
                ]
            )
        seen_m15: set[int] = set()
        used: set[int] = set()
        for r in range(1, 6):
            s1, s2, s3, used = derive_m15_seed_tuple(r, used_seeds=used)
            for s in (s1, s2, s3):
                self.assertNotIn(s, prior)
                self.assertNotIn(s, seen_m15)
                seen_m15.add(s)

    def test_end_to_end_synthetic_m15_replicate_immutability_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = _make_fake_mnist_bundle(num_train=64, num_test=32, seed=21)
            set_seed(55, deterministic=True, device="cpu")
            src_model = BaselineMLP(input_dim=784, hidden_dim=32, output_dim=10)
            src_ckpt = tmp_path / "src_h9.pt"
            torch.save(
                {
                    "model_state_dict": src_model.state_dict(),
                    "model_config": src_model.get_config(),
                    "experiment_id": "synthetic_m14_rep1",
                },
                src_ckpt,
            )
            src_sha_before = sha256_file(src_ckpt)

            m14_sp = derive_replicate_seed_plan(num_replicates=2)
            fake_ref_epochs = [
                {
                    "epoch": ep,
                    "train_loss": 0.5 / (ep + 1),
                    "train_accuracy": 0.1 + 0.15 * ep,
                    "train_metric_mode": "end_of_epoch_eval",
                    "online_train_loss": None if ep == 0 else 0.4,
                    "online_train_accuracy": None if ep == 0 else 0.5,
                    "test_loss": 0.6 / (ep + 1),
                    "test_accuracy": 0.1 + 0.14 * ep,
                    "train_duration_sec": 0.1,
                    "eval_duration_sec": 0.05,
                }
                for ep in range(4)
            ]
            m14_ref = {
                "h9_experienced_curve": {"final_test_accuracy": 0.50},
                "fresh_reference_curve": {
                    "epochs": fake_ref_epochs,
                    "total_train_time_sec": 0.3,
                    "total_eval_time_sec": 0.2,
                    "final_test_accuracy": fake_ref_epochs[-1]["test_accuracy"],
                    "final_test_loss": fake_ref_epochs[-1]["test_loss"],
                },
                "fresh_sub_epoch": [
                    {"step": 0, "samples_seen": 0, "test_accuracy": 0.1, "test_loss": 2.3},
                    {"step": 1, "samples_seen": 32, "test_accuracy": 0.2, "test_loss": 2.0},
                ],
            }

            plan = M15ReplicatePlan(
                replicate_index=1,
                m14_experiment_id="synthetic_m14_rep1",
                source_h9_checkpoint=str(src_ckpt),
                source_h9_sha256=src_sha_before,
                m14_summary_path="none",
                m14_seed_spec=m14_sp[0],
                selection_sampling_seed=15011,
                random_selection_seed=15012,
                param_reset_seed=15013,
            )

            out_dir = tmp_path / "m15_bundle"
            ckpt_dir = tmp_path / "m15_ckpts"
            res = run_single_m15_replicate(
                plan,
                m14_ref,
                mnist_bundle=bundle,
                bundle_dir=out_dir,
                checkpoint_root=ckpt_dir,
                device=torch.device("cpu"),
                recycle_budget=4,
                samples_per_task=5,
                probe_epochs=3,
                batch_size=32,
                test_batch_size=32,
                eval_steps=(0, 1, 2),
            )
            self.assertEqual(sha256_file(src_ckpt), src_sha_before)
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["arms"]["baseline"]["param_audit"]["total_modified_parameters"], 0)
            self.assertEqual(res["arms"]["random"]["selection"]["selected_count"], 4)
            self.assertEqual(res["arms"]["similarity"]["selection"]["selected_count"], 4)

            # Create a second slightly shifted outcome to verify statistical analysis & bundle writer.
            plan2 = M15ReplicatePlan(
                replicate_index=2,
                m14_experiment_id="synthetic_m14_rep2",
                source_h9_checkpoint=str(src_ckpt),
                source_h9_sha256=src_sha_before,
                m14_summary_path="none",
                m14_seed_spec=m14_sp[1],
                selection_sampling_seed=15021,
                random_selection_seed=15022,
                param_reset_seed=15023,
            )
            res2 = run_single_m15_replicate(
                plan2,
                m14_ref,
                mnist_bundle=bundle,
                bundle_dir=out_dir,
                checkpoint_root=ckpt_dir,
                device=torch.device("cpu"),
                recycle_budget=4,
                samples_per_task=5,
                probe_epochs=3,
                batch_size=32,
                test_batch_size=32,
                eval_steps=(0, 1, 2),
            )
            # Force a known step=25 row only if present; eval_steps in synthetic lacked 25 so test compute with real sub_epoch key=1:
            for r in (res, res2):
                for a in r["arms"].values():
                    a["sub_epoch_points"].append({"step": 25, "samples_seen": 25, "test_accuracy": 0.4, "test_loss": 1.2})

            stats = compute_m15_statistical_analysis([res, res2])
            self.assertIn("primary_endpoint", stats)
            self.assertEqual(stats["n_replicates"], 2)

            # Verify bundle CSV + JSON export works cleanly & baseline pre_probe equals source H9.
            from research.reproducibility import get_git_reproducibility_info
            written = write_m15_bundle(
                bundle_dir=out_dir,
                experiment_id="synthetic_m15_test",
                git_info=get_git_reproducibility_info(tmp_path),
                device_str="cpu",
                replicate_outcomes=[res, res2],
                failed_runs=[],
                stats=stats,
            )
            self.assertTrue(Path(written["replicate_arm_metrics"]).exists())
            self.assertTrue(Path(written["statistical_analysis"]).exists())
            base_pre = torch.load(res["arms"]["baseline"]["pre_probe_checkpoint"], map_location="cpu", weights_only=True)
            self.assertTrue(
                torch.equal(
                    base_pre["model_state_dict"]["fc1.weight"],
                    src_model.state_dict()["fc1.weight"],
                )
            )


if __name__ == "__main__":
    unittest.main()
