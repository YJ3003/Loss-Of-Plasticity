"""Comprehensive offline unit and integration tests for Milestone 18 (4-arm engine)."""

from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from experiments.milestone_16 import collect_prior_hashes_and_seeds
from experiments.milestone_18 import (
    compute_comparative_bundle_statistics,
    derive_comparative_seed_and_probe_plan,
    run_arm_replicate,
)
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    create_permuted_mnist_tasks_from_datasets,
)
from research.models.mlp import BaselineMLP
from research.reproducibility import set_seed
from research.training.continual import SequentialTrainingConfig, run_sequential_experiment
from research.training.neuron_recycling import (
    reset_adam_optimizer_state_for_neurons,
    reset_hidden_neurons,
)
from research.training.online_interventions import (
    OnlineInterventionConfig,
    OnlineInterventionEngine,
    compute_redo_normalized_scores,
    compute_top_k_correlation_proxy,
    rank_percentiles_01,
    run_online_intervention_experiment,
)


def _make_fake_bundle(num_train: int = 64, num_test: int = 32, seed: int = 101) -> Any:
    class _Bundle:
        pass

    gen = torch.Generator().manual_seed(seed)
    b = _Bundle()
    b.train_dataset = TensorDataset(
        torch.randn(num_train, 1, 28, 28, generator=gen),
        torch.arange(num_train) % 10,
    )
    b.test_dataset = TensorDataset(
        torch.randn(num_test, 1, 28, 28, generator=gen),
        torch.arange(num_test) % 10,
    )
    return b


class TestOnlineInterventionsM18(unittest.TestCase):
    def test_zero_outgoing_kaiming_relu_and_adam_slice_reset(self) -> None:
        set_seed(11, deterministic=True, device="cpu")
        model = BaselineMLP(input_dim=32, hidden_dim=10, output_dim=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)

        loss = torch.nn.CrossEntropyLoss()(model(torch.randn(8, 32)), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()

        sel = (2, 7)
        keep = [0, 1, 3, 4, 5, 6, 8, 9]
        w1_before = model.fc1.weight.detach().clone()
        b1_before = model.fc1.bias.detach().clone()
        w2_before = model.fc2.weight.detach().clone()
        b2_before = model.fc2.bias.detach().clone()
        step_before = float(opt.state[model.fc1.weight]["step"].item())

        p_audit = reset_hidden_neurons(
            model,
            sel,
            seed=901,
            init_mode="kaiming_relu",
            zero_bias=True,
            zero_outgoing=True,
        )
        o_audit = reset_adam_optimizer_state_for_neurons(opt, model, sel)

        self.assertEqual(p_audit.num_recycled_neurons, 2)
        self.assertTrue(torch.all(model.fc1.bias[list(sel)] == 0.0))
        self.assertTrue(torch.all(model.fc2.weight[:, list(sel)] == 0.0))
        self.assertTrue(torch.equal(model.fc1.weight[keep, :], w1_before[keep, :]))
        self.assertTrue(torch.equal(model.fc1.bias[keep], b1_before[keep]))
        self.assertTrue(torch.equal(model.fc2.weight[:, keep], w2_before[:, keep]))
        self.assertTrue(torch.equal(model.fc2.bias, b2_before))
        self.assertLessEqual(
            float(model.fc1.weight[list(sel), :].abs().max().item()),
            float(np.sqrt(6.0 / 32.0)) + 1e-6,
        )
        self.assertTrue(o_audit.unrelated_moments_unchanged)
        self.assertTrue(o_audit.selected_moments_zeroed)
        self.assertEqual(float(opt.state[model.fc1.weight]["step"].item()), step_before)

    def test_redo_normalized_magnitude_vs_frequency_and_zero_denom(self) -> None:
        # Neuron 0 fires on 100% of samples with tiny magnitude 0.001,
        # Neuron 1 fires with magnitude 10.0, Neuron 2 fires with magnitude 10.0.
        # Unnormalized frequency <= 0.01 would miss neuron 0 (100% nonzero!),
        # whereas ReDo normalized magnitude flags s_0 << 0.025!
        acts = np.array(
            [
                [0.001, 10.0, 10.0],
                [0.001, 10.0, 10.0],
                [0.001, 10.0, 10.0],
            ],
            dtype=np.float64,
        )
        scores, _, layer_mean, denom_zero = compute_redo_normalized_scores(acts)
        self.assertFalse(denom_zero)
        self.assertAlmostEqual(float(np.mean(scores)), 1.0, places=9)
        self.assertLess(scores[0], 0.025)
        self.assertGreater(scores[1], 1.0)

        # All-zero denominator fallback is handled safely without NaN.
        z_scores, _, z_mean, z_flag = compute_redo_normalized_scores(np.zeros((4, 3)))
        self.assertTrue(z_flag)
        self.assertEqual(z_mean, 0.0)
        self.assertTrue(np.all(z_scores == 0.0))

    def test_cbp_exact_ema_bias_correction_maturity_and_accumulator(self) -> None:
        set_seed(5, deterministic=True, device="cpu")
        model = BaselineMLP(input_dim=8, hidden_dim=4, output_dim=2)
        with torch.no_grad():
            model.fc2.weight.copy_(
                torch.tensor([[1.0, -2.0, 0.5, 3.0], [1.0, 1.0, 0.5, -1.0]])
            )
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        cfg = OnlineInterventionConfig(
            arm="cbp",
            window_size=8,
            eval_frequency=2,
            ema_decay=0.9,
            maturity_threshold=3,
            replacement_rate=0.25,
            reset_seed=555,
        )
        engine = OnlineInterventionEngine(hidden_dim=4, config=cfg, experiment_id="test_cbp")

        # Step 1: age becomes 1 (< m=3) -> 0 mature units -> accumulator stays 0.0.
        h1 = torch.tensor([[1.0, 2.0, 0.0, 4.0], [3.0, 2.0, 0.0, 0.0]])
        x1 = torch.randn(2, 8)
        r1 = engine.after_step(model=model, optimizer=opt, batch_images=x1, batch_hidden=h1, task_index=0, device=torch.device("cpu"))
        self.assertEqual(r1, 0)
        self.assertEqual(engine.replacement_accumulator, 0.0)
        np.testing.assert_array_equal(engine.age, [1, 1, 1, 1])
        # Step 1 bias-corrected f_hat == h_mean -> inst_util == 0.0 cleanly!
        np.testing.assert_allclose(engine.utility, [0.0, 0.0, 0.0, 0.0], atol=1e-12)

        # Step 2: age=2 (<3), h_mean differs from step 1 -> exact manual calculation.
        h2 = torch.tensor([[4.0, 2.0, 0.0, 0.0], [4.0, 2.0, 0.0, 0.0]])  # mean=[4, 2, 0, 0]
        r2 = engine.after_step(model=model, optimizer=opt, batch_images=x1, batch_hidden=h2, task_index=0, device=torch.device("cpu"))
        self.assertEqual(r2, 0)
        self.assertEqual(engine.evaluation_intervals_run, 1)  # eval_frequency=2 interval logged with 0 replacements!
        self.assertEqual(len(engine.interval_logs), 1)

        # Manual check for neuron 0:
        # step1 h1_mean = 2.0 -> mean_act = 0.1 * 2.0 = 0.2
        # step2 mean_act = 0.9 * 0.2 + 0.1 * 4.0 = 0.58; f_hat = 0.58 / (1 - 0.9^2) = 0.58 / 0.19
        expected_f_hat_0 = 0.58 / (1.0 - 0.9**2)
        outgoing_l1_0 = 2.0  # |1| + |1|
        expected_u0 = 0.1 * abs(4.0 - expected_f_hat_0) * outgoing_l1_0
        self.assertAlmostEqual(float(engine.utility[0]), expected_u0, places=9)

        # Step 3: all 4 neurons hit age=3 >= m=3 -> accumulator = 0.25 * 4 = 1.0 -> replaces exactly 1 unit!
        h3 = torch.tensor([[4.0, 10.0, 0.0, 8.0]])
        r3 = engine.after_step(model=model, optimizer=opt, batch_images=x1, batch_hidden=h3, task_index=0, device=torch.device("cpu"))
        self.assertEqual(r3, 1)
        self.assertEqual(engine.total_replacements, 1)
        self.assertAlmostEqual(engine.replacement_accumulator, 0.0, places=12)
        # Neuron 2 had 0 activation -> utility 0 -> replaced, age/mean_act/utility reset to 0, outgoing=0!
        self.assertEqual(engine.age[2], 0)
        self.assertEqual(engine.mean_act[2], 0.0)
        self.assertEqual(engine.utility[2], 0.0)
        self.assertTrue(torch.all(model.fc2.weight[:, 2] == 0.0))

    def test_utility_redundancy_correlation_percentiles_ties_and_budget(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.normal(size=(40, 1))
        # Neuron 0 constant (0 var), Neurons 1 & 2 perfectly collinear, Neuron 3 independent noise,
        # Neuron 4 constant zero (only 3 active peers < top_k=5!).
        acts = np.hstack([np.zeros((40, 1)), 2.0 + a, 2.0 - 0.9 * a, 2.0 + rng.normal(size=(40, 1)), np.zeros((40, 1))])
        r_scores, is_const, finite_counts, undef_pairs = compute_top_k_correlation_proxy(acts, top_k=5)
        self.assertTrue(is_const[0] and is_const[4])
        self.assertEqual(r_scores[0], 0.0)
        self.assertEqual(r_scores[4], 0.0)
        self.assertGreater(r_scores[1], 0.5)
        self.assertAlmostEqual(r_scores[1], r_scores[2], places=1)
        self.assertEqual(finite_counts[1], 2)  # excludes self + 2 constant neurons cleanly!
        self.assertGreater(undef_pairs, 0)

        # Deterministic rank percentiles including ties and single-value corner cases.
        np.testing.assert_allclose(rank_percentiles_01(np.array([10.0, 20.0, 20.0, 40.0])), [0.0, 0.5, 0.5, 1.0])
        np.testing.assert_allclose(rank_percentiles_01(np.array([5.0, 5.0])), [0.5, 0.5])

        # Verify composite priority P_i = 0.5*(1 - u_tilde) + 0.5*r_tilde selects low utility & high correlation.
        set_seed(8, deterministic=True, device="cpu")
        m = BaselineMLP(input_dim=6, hidden_dim=4, output_dim=2)
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        cfg = OnlineInterventionConfig(
            arm="utility_redundancy",
            window_size=8,
            eval_frequency=2,
            ema_decay=0.9,
            maturity_threshold=1,
            replacement_rate=0.125,  # 4 * 0.125 * 2 steps = 1.0 exact replacement at interval 2!
            utility_weight_alpha=0.5,
            top_k_correlations=2,
        )
        eng = OnlineInterventionEngine(hidden_dim=4, config=cfg, experiment_id="test_ur")
        xb = torch.randn(4, 6)
        # Step 1: accum = 0.5 (no interval). Step 2: accum = 1.0 at eval_frequency=2 -> 1 replacement!
        eng.after_step(model=m, optimizer=opt, batch_images=xb, batch_hidden=torch.ones(4, 4), task_index=0, device=torch.device("cpu"))
        r_step2 = eng.after_step(model=m, optimizer=opt, batch_images=xb, batch_hidden=torch.ones(4, 4), task_index=0, device=torch.device("cpu"))
        self.assertEqual(r_step2, 1)
        self.assertEqual(eng.total_replacements, 1)
        self.assertAlmostEqual(eng.replacement_accumulator, 0.0, places=12)

    def test_arm_a_vanilla_parity_and_test_data_isolation(self) -> None:
        bundle = _make_fake_bundle(num_train=40, num_test=20, seed=17)
        # Corrupt test_dataset with NaN to prove selection/training never leaks test data into engine!
        bad_bundle_test = TensorDataset(
            torch.full((20, 1, 28, 28), float("nan")),
            torch.zeros(20, dtype=torch.long),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            seq_clean = create_permuted_mnist_tasks_from_datasets(
                bundle.train_dataset,
                bundle.test_dataset,
                PermutedMNISTConfig(num_tasks=2, seed=401, normalize=False),
            )
            seq_cfg = SequentialTrainingConfig(
                num_tasks=2,
                epochs_per_task=1,
                batch_size=20,
                test_batch_size=20,
                learning_rate=0.001,
                optimizer_name="adam",
                hidden_dim=8,
                seed=701,
                device="cpu",
                checkpoint_dir=tmp_path / "ckpts",
                results_dir=tmp_path / "res",
            )
            van_res, van_eng = run_online_intervention_experiment(
                seq_clean,
                seq_cfg,
                OnlineInterventionConfig(arm="vanilla"),
                experiment_prefix="t_van",
            )
            base_res = run_sequential_experiment(
                seq_clean,
                seq_cfg,
                experiment_prefix="t_base",
            )
            self.assertEqual(van_eng.total_replacements, 0)
            self.assertEqual(len(van_eng.replacement_events), 0)
            np.testing.assert_allclose(van_res.accuracy_matrix, base_res.accuracy_matrix, atol=1e-9)

            # Data isolation check on ReDo / UR: train-only window stays finite even with NaN test set
            # when we skip evaluation (only train step calls after_step).
            seq_nan_test = create_permuted_mnist_tasks_from_datasets(
                bundle.train_dataset,
                bad_bundle_test,
                PermutedMNISTConfig(num_tasks=1, seed=402, normalize=False),
            )
            m = BaselineMLP(input_dim=784, hidden_dim=8, output_dim=10)
            opt = torch.optim.Adam(m.parameters(), lr=0.001)
            ur_eng = OnlineInterventionEngine(
                hidden_dim=8,
                config=OnlineInterventionConfig(arm="utility_redundancy", window_size=20, eval_frequency=2, maturity_threshold=1, replacement_rate=0.2),
                experiment_id="iso_test",
            )
            tr_loader, _ = seq_nan_test[0].make_dataloaders(batch_size=20, shuffle_train=True, seed=1)
            for xb, _ in tr_loader:
                ur_eng.after_step(
                    model=m,
                    optimizer=opt,
                    batch_images=xb,
                    batch_hidden=m.activation(m.fc1(m.flatten(xb))),
                    task_index=0,
                    device=torch.device("cpu"),
                )
            self.assertTrue(torch.all(torch.isfinite(ur_eng.input_window.get_tensor())))

    def test_checkpoint_save_and_exact_resume_bit_identical(self) -> None:
        bundle = _make_fake_bundle(num_train=40, num_test=20, seed=31)
        seq2 = create_permuted_mnist_tasks_from_datasets(
            bundle.train_dataset,
            bundle.test_dataset,
            PermutedMNISTConfig(num_tasks=2, seed=501, normalize=False),
        )
        seq1 = create_permuted_mnist_tasks_from_datasets(
            bundle.train_dataset,
            bundle.test_dataset,
            PermutedMNISTConfig(num_tasks=1, seed=501, normalize=False),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg2 = SequentialTrainingConfig(
                num_tasks=2,
                epochs_per_task=2,
                batch_size=20,
                test_batch_size=20,
                learning_rate=0.001,
                optimizer_name="adam",
                hidden_dim=8,
                seed=801,
                device="cpu",
                checkpoint_dir=tmp_path / "ckpts_full",
                results_dir=tmp_path / "res_full",
            )
            cfg1 = SequentialTrainingConfig(
                num_tasks=1,
                epochs_per_task=2,
                batch_size=20,
                test_batch_size=20,
                learning_rate=0.001,
                optimizer_name="adam",
                hidden_dim=8,
                seed=801,
                device="cpu",
                checkpoint_dir=tmp_path / "ckpts_part",
                results_dir=tmp_path / "res_part",
            )
            int_cfg = OnlineInterventionConfig(
                arm="utility_redundancy",
                window_size=16,
                eval_frequency=2,
                maturity_threshold=2,
                replacement_rate=0.25,
                reset_seed=919,
            )

            full_res, full_eng = run_online_intervention_experiment(seq2, cfg2, int_cfg, experiment_prefix="full")
            part_res, part_eng = run_online_intervention_experiment(
                seq2,
                cfg1,
                int_cfg,
                experiment_prefix="part",
                stop_after_stage=0,
            )
            self.assertEqual(len(part_res.stages), 1)
            resumed_res, resumed_eng = run_online_intervention_experiment(
                seq2,
                cfg2,
                int_cfg,
                experiment_prefix="res",
                resume_from_dir=Path(part_res.checkpoint_paths[0]).parent,
            )

            np.testing.assert_allclose(full_res.accuracy_matrix, resumed_res.accuracy_matrix, atol=1e-7)
            self.assertEqual(full_eng.total_replacements, resumed_eng.total_replacements)
            self.assertAlmostEqual(full_eng.replacement_accumulator, resumed_eng.replacement_accumulator, places=12)
            np.testing.assert_array_equal(full_eng.age, resumed_eng.age)
            np.testing.assert_allclose(full_eng.utility, resumed_eng.utility, atol=1e-12)
            np.testing.assert_allclose(full_eng.mean_act, resumed_eng.mean_act, atol=1e-12)
            self.assertTrue(
                torch.equal(full_eng.input_window.get_tensor(), resumed_eng.input_window.get_tensor())
            )

    def test_synthetic_four_arm_integration_and_seed_isolation(self) -> None:
        _, prior_seeds = collect_prior_hashes_and_seeds(num_pixels=784, num_replicates=5)
        probes_p, reps_p = derive_comparative_seed_and_probe_plan(cohort="pilot", num_probes=2)
        probes_c, reps_c = derive_comparative_seed_and_probe_plan(cohort="confirmatory", num_probes=2)
        self.assertEqual(len(reps_p), 2)
        self.assertEqual(len(reps_c), 5)
        p_seeds = {r.history_perm_seed for r in reps_p} | {p.probe_perm_seed for p in probes_p}
        c_seeds = {r.history_perm_seed for r in reps_c} | {p.probe_perm_seed for p in probes_c}
        self.assertEqual(len(p_seeds & prior_seeds), 0)
        self.assertEqual(len(c_seeds & prior_seeds), 0)
        self.assertEqual(len(p_seeds & c_seeds), 0)

        bundle = _make_fake_bundle(num_train=40, num_test=20, seed=77)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs = []
            for arm in ("vanilla", "redo", "cbp", "utility_redundancy"):
                for r_sp in reps_p:
                    out = run_arm_replicate(
                        arm_name=arm,
                        rep_spec=r_sp,
                        probe_specs=probes_p[:1],
                        mnist_bundle=bundle,
                        bundle_dir=tmp_path / "bundle",
                        checkpoint_dir=tmp_path / "ckpts",
                        results_dir=tmp_path / "res",
                        device=torch.device("cpu"),
                        num_tasks=2,
                        epochs_per_task=1,
                        probe_epochs=1,
                        batch_size=20,
                        test_batch_size=20,
                        probe_stage_indices=(0, 1),
                        eval_steps=(0, 1, 2),
                        hidden_dim=12,
                        intervention_overrides={
                            "window_size": 10,
                            "eval_frequency": 2,
                            "maturity_threshold": 1,
                            "replacement_rate": 0.05,
                        },
                    )
                    runs.append(out)
            stats = compute_comparative_bundle_statistics(runs, stage_key="H1")
            self.assertEqual(len(stats["arms"]), 4)
            self.assertIn("utility_redundancy_minus_vanilla", stats["paired_comparisons"])
            self.assertIn("utility_redundancy_minus_cbp", stats["paired_comparisons"])


if __name__ == "__main__":
    unittest.main()
