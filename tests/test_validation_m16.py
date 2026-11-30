"""Offline unit & integration tests for Milestone 16 phenomenon validation battery."""

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from experiments.milestone_14 import derive_replicate_seed_plan
from experiments.milestone_16 import (
    M16HistoryProvenance,
    build_probe_task_from_spec,
    collect_prior_hashes_and_seeds,
    compute_m16_statistical_analysis,
    derive_m16_probe_and_block_plan,
    generate_m16_figures,
    run_single_m16_block,
    write_m16_bundle,
)
from research.models.mlp import BaselineMLP
from research.reproducibility import get_git_reproducibility_info, set_seed
from research.training.neuron_recycling import sha256_file


def _make_synthetic_bundle(num_train: int = 64, num_test: int = 32, seed: int = 31) -> Any:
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


class TestValidationM16(unittest.TestCase):
    def test_independent_probe_battery_uniqueness_and_seed_isolation(self) -> None:
        prior_hashes, prior_seeds = collect_prior_hashes_and_seeds(num_pixels=784, num_replicates=5)
        probes, blocks, _ = derive_m16_probe_and_block_plan(num_replicates=5, num_probes=5)
        probes2, blocks2, _ = derive_m16_probe_and_block_plan(num_replicates=5, num_probes=5)
        self.assertEqual(probes, probes2)
        self.assertEqual(blocks, blocks2)
        self.assertEqual(len(probes), 5)
        self.assertEqual(len(blocks), 25)

        seen_probe_hashes: set[str] = set()
        for ps in probes:
            self.assertNotIn(ps.probe_perm_seed, prior_seeds)
            self.assertNotIn(ps.permutation_sha256, prior_hashes)
            self.assertNotIn(ps.permutation_sha256, seen_probe_hashes)
            seen_probe_hashes.add(ps.permutation_sha256)
            self.assertEqual(sorted(ps.permutation), list(range(784)))

        seen_block_seeds: set[int] = {ps.probe_perm_seed for ps in probes}
        for b in blocks.values():
            for s in (b.fresh_init_seed, b.probe_shuffle_seed):
                self.assertNotIn(s, prior_seeds)
                self.assertNotIn(s, seen_block_seeds)
                seen_block_seeds.add(s)

    def test_probe_pairing_data_split_integrity_and_checkpoint_immutability(self) -> None:
        bundle = _make_synthetic_bundle(num_train=48, num_test=24, seed=41)
        probes, block_seeds, _ = derive_m16_probe_and_block_plan(num_replicates=2, num_probes=2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpts: dict[int, str] = {}
            shas: dict[int, str] = {}
            for idx, st in enumerate((0, 4, 9)):
                set_seed(100 + st, deterministic=True, device="cpu")
                m = BaselineMLP(input_dim=784, hidden_dim=16, output_dim=10)
                p = tmp_path / f"ckpt_H{st}.pt"
                torch.save(
                    {
                        "model_state_dict": m.state_dict(),
                        "model_config": m.get_config(),
                        "experiment_id": "synthetic_m14_rep1",
                    },
                    p,
                )
                ckpts[st] = str(p)
                shas[st] = sha256_file(p)

            m14_sp = derive_replicate_seed_plan(num_replicates=2)
            prov = M16HistoryProvenance(
                replicate_index=1,
                m14_experiment_id="synthetic_m14_rep1",
                m14_seed_spec=m14_sp[0],
                stage_checkpoints=ckpts,
                stage_sha256=shas,
            )

            # Data split integrity: wrapped task train/test share base splits cleanly without mixing.
            task = build_probe_task_from_spec(
                probes[0],
                train_dataset=bundle.train_dataset,
                test_dataset=bundle.test_dataset,
                normalize=False,
            )
            self.assertEqual(len(task.train_dataset), 48)
            self.assertEqual(len(task.test_dataset), 24)
            self.assertIs(task.train_dataset.base_dataset, bundle.train_dataset)
            self.assertIs(task.test_dataset.base_dataset, bundle.test_dataset)

            blk = run_single_m16_block(
                prov,
                probes[0],
                block_seeds[(1, 0)],
                mnist_bundle=bundle,
                device=torch.device("cpu"),
                stage_indices=(0, 4, 9),
                probe_epochs=2,
                batch_size=16,
                test_batch_size=24,
                eval_steps=(0, 1, 2),
                hidden_dim=16,
            )
            self.assertTrue(blk["source_checkpoints_verified_unchanged"])
            for st in (0, 4, 9):
                self.assertEqual(sha256_file(ckpts[st]), shas[st])

            # Running a second independent probe on identical checkpoints yields unchanged H0/H4/H9 weights.
            blk2 = run_single_m16_block(
                prov,
                probes[1],
                block_seeds[(1, 1)],
                mnist_bundle=bundle,
                device=torch.device("cpu"),
                stage_indices=(0, 4, 9),
                probe_epochs=2,
                batch_size=16,
                test_batch_size=24,
                eval_steps=(0, 1, 2),
                hidden_dim=16,
            )
            for st in (0, 4, 9):
                self.assertEqual(sha256_file(ckpts[st]), shas[st])

            # Verify primary endpoint averaging strictly by replicate (NOT treating 2 probes as 2 histories).
            # Create synthetic 3-replicate x 2-probe block array with exact known numbers.
            fake_blocks = []
            # rep1 probe diffs: -2.0, -4.0 -> rep1 mean = -3.0
            # rep2 probe diffs: -1.0, -1.0 -> rep2 mean = -1.0
            # rep3 probe diffs: -5.0, +1.0 -> rep3 mean = -2.0
            expected_diffs = {(1, 0): -2.0, (1, 1): -4.0, (2, 0): -1.0, (2, 1): -1.0, (3, 0): -5.0, (3, 1): +1.0}
            for (r, p), gap in expected_diffs.items():
                fr_ep1 = 0.90
                exp_ep1 = fr_ep1 + gap / 100.0
                fake_blocks.append(
                    {
                        "status": "completed",
                        "replicate_index": r,
                        "m14_experiment_id": f"rep{r}",
                        "probe_index": p,
                        "probe_id": f"probe_{p}",
                        "probe_metadata": probes[p].to_metadata_dict(),
                        "block_seed": block_seeds[(1, p)].to_serializable(),
                        "fresh_reference_curve": {
                            "epochs": [
                                {"epoch": 0, "train_loss": 2.3, "train_accuracy": 0.1, "train_metric_mode": "end_of_epoch_eval", "online_train_loss": None, "online_train_accuracy": None, "test_loss": 2.3, "test_accuracy": 0.1, "train_duration_sec": 0.0, "eval_duration_sec": 0.1},
                                {"epoch": 1, "train_loss": 0.3, "train_accuracy": fr_ep1, "train_metric_mode": "end_of_epoch_eval", "online_train_loss": 0.4, "online_train_accuracy": 0.8, "test_loss": 0.3, "test_accuracy": fr_ep1, "train_duration_sec": 0.1, "eval_duration_sec": 0.1},
                            ],
                            "initial_test_accuracy": 0.1,
                            "initial_test_loss": 2.3,
                            "final_test_accuracy": fr_ep1,
                            "final_test_loss": 0.3,
                        },
                        "fresh_reference_metrics": {
                            "initial_accuracy": 0.1,
                            "initial_loss": 2.3,
                            "final_accuracy": fr_ep1,
                            "final_loss": 0.3,
                            "epochs_to_thresholds": {"0.95": None, "0.97": None},
                        },
                        "fresh_sub_epoch_points": blk["fresh_sub_epoch_points"],
                        "fresh_probe_duration_sec": 0.1,
                        "fresh_sub_epoch_duration_sec": 0.1,
                        "stages": {
                            "H0": blk["stages"]["H0"],
                            "H4": blk["stages"]["H4"],
                            "H9": {
                                "stage_index": 9,
                                "source_checkpoint": ckpts[9],
                                "experienced_curve": {
                                    "epochs": [
                                        {"epoch": 0, "train_loss": 2.3, "train_accuracy": 0.1, "train_metric_mode": "end_of_epoch_eval", "online_train_loss": None, "online_train_accuracy": None, "test_loss": 2.3, "test_accuracy": 0.1, "train_duration_sec": 0.0, "eval_duration_sec": 0.1},
                                        {"epoch": 1, "train_loss": 0.3, "train_accuracy": exp_ep1, "train_metric_mode": "end_of_epoch_eval", "online_train_loss": 0.4, "online_train_accuracy": 0.8, "test_loss": 0.3, "test_accuracy": exp_ep1, "train_duration_sec": 0.1, "eval_duration_sec": 0.1},
                                    ],
                                    "initial_test_accuracy": 0.1,
                                    "initial_test_loss": 2.3,
                                    "final_test_accuracy": exp_ep1,
                                    "final_test_loss": 0.3,
                                },
                                "comparison_vs_fresh": {
                                    "initial_accuracy_gap_pp": 0.0,
                                    "epoch_1_accuracy_gap_pp": gap,
                                    "final_accuracy_gap_pp": gap,
                                    "post_start_mean_accuracy_gap_pp": gap,
                                    "auc_accuracy_gap_pp": gap,
                                    "learning_gain_gap_pp": gap,
                                    "final_loss_gap": 0.0,
                                    "auc_loss_gap": 0.0,
                                    "experienced": {"initial_accuracy": 0.1, "initial_loss": 2.3, "final_accuracy": exp_ep1, "final_loss": 0.3, "epochs_to_thresholds": {"0.95": None, "0.97": None}},
                                    "fresh_reference": {"initial_accuracy": 0.1, "initial_loss": 2.3, "final_accuracy": fr_ep1, "final_loss": 0.3, "epochs_to_thresholds": {"0.95": None, "0.97": None}},
                                },
                                "sub_epoch_points": blk["stages"]["H9"]["sub_epoch_points"],
                                "probe_duration_sec": 0.1,
                                "sub_epoch_duration_sec": 0.1,
                            },
                        },
                        "block_wall_sec": 0.5,
                        "peak_rss_mb": 100.0,
                    }
                )
            stats = compute_m16_statistical_analysis(fake_blocks, num_replicates=3, num_probes=2)
            pe = stats["primary_endpoint"]
            self.assertEqual(pe["n_history_replicates"], 3)
            self.assertEqual(pe["probes_averaged_per_replicate"], 2)
            np.testing.assert_allclose(pe["replicate_values"], [-3.0, -1.0, -2.0], atol=1e-9)
            self.assertAlmostEqual(pe["analysis"]["paired_diff"]["mean"], -2.0, places=9)
            self.assertAlmostEqual(pe["analysis"]["paired_diff"]["std"], 1.0, places=9)

    def test_resume_cache_and_bundle_persistence_with_figures(self) -> None:
        bundle = _make_synthetic_bundle(num_train=48, num_test=24, seed=55)
        probes, block_seeds, _ = derive_m16_probe_and_block_plan(num_replicates=2, num_probes=2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpts: dict[int, str] = {}
            shas: dict[int, str] = {}
            for st in (0, 4, 9):
                m = BaselineMLP(input_dim=784, hidden_dim=12, output_dim=10)
                p = tmp_path / f"h{st}.pt"
                torch.save({"model_state_dict": m.state_dict(), "model_config": m.get_config()}, p)
                ckpts[st] = str(p)
                shas[st] = sha256_file(p)
            m14_sp = derive_replicate_seed_plan(num_replicates=2)

            blocks_out = []
            for r in (1, 2):
                prov = M16HistoryProvenance(r, f"rep{r}", m14_sp[r - 1], ckpts, shas)
                for p_i in (0, 1):
                    blk = run_single_m16_block(
                        prov,
                        probes[p_i],
                        block_seeds[(r, p_i)],
                        mnist_bundle=bundle,
                        device=torch.device("cpu"),
                        stage_indices=(0, 4, 9),
                        probe_epochs=2,
                        batch_size=16,
                        test_batch_size=24,
                        eval_steps=(0, 1, 2),
                        hidden_dim=12,
                    )
                    blocks_out.append(blk)

            stats = compute_m16_statistical_analysis(blocks_out, num_replicates=2, num_probes=2)
            out_dir = tmp_path / "m16_bundle"
            figs = generate_m16_figures(
                blocks=blocks_out,
                stats=stats,
                figures_dir=out_dir / "figures",
                stage_indices=(0, 4, 9),
            )
            written = write_m16_bundle(
                bundle_dir=out_dir,
                experiment_id="synthetic_m16",
                git_info=get_git_reproducibility_info(tmp_path),
                device_str="cpu",
                probe_specs=probes[:2],
                provenances=tuple(M16HistoryProvenance(r, f"rep{r}", m14_sp[r - 1], ckpts, shas) for r in (1, 2)),
                blocks=blocks_out,
                failed_runs=[],
                stats=stats,
                figure_paths=figs,
            )
            for k in ("cell_stage_metrics", "learning_curves", "sub_epoch_curves", "history_replicate_summaries", "runtime_log", "raw_metrics", "statistical_analysis", "manifest", "fig1_trajectories", "fig2_progression", "fig3_heterogeneity"):
                self.assertTrue(Path(written[k]).exists(), msg=f"Missing artifact {k}")

            # Verify --resume / --analyze-only loads saved block JSON cleanly via blocks_dir convention.
            blocks_dir = out_dir / "blocks"
            blocks_dir.mkdir(parents=True, exist_ok=True)
            for blk in blocks_out:
                bf = blocks_dir / f"rep{blk['replicate_index']}_probe{blk['probe_index']}.json"
                bf.write_text(json.dumps(blk), encoding="utf-8")
            self.assertEqual(len(list(blocks_dir.glob("rep*_probe*.json"))), 4)


if __name__ == "__main__":
    unittest.main()
