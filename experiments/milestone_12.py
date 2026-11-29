"""Milestone 12 experiment: plasticity protocol validation & sensitivity suite.

Executes:
1. Phase 3 Budget-Truncation Analysis on existing Milestone 11 raw curves (B=1..5).
2. Phase 3 Sub-Epoch Step-Level Probe on M11 H0 & H4 checkpoints vs fresh reference.
3. Phase 4 Sensitivity A: Reduced capacity (hidden_dim=64) across 5 Permuted MNIST tasks.
4. Phase 4 Sensitivity B: Extended history exposure (10 Permuted MNIST tasks, probing at H0, H4, H9).
5. Phase 5 Multi-Seed Evaluation: Paired seeds (43, 44) matching M11's seed=42 protocol,
   aggregated across n=3 paired seeds (42, 43, 44).

Preserves all historical M9/M10/M11 raw data untouched and records complete Git
reproducibility metadata under a unique ``results/milestone_12_*`` directory.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import torchvision

from research.analysis.plasticity_metrics import (
    compare_probe_curves,
    evaluate_sub_epoch_probe,
    summarize_paired_differences,
)
from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    build_permuted_mnist,
    build_permuted_mnist_probe_task,
)
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    get_device_info,
    get_git_reproducibility_info,
    resolve_device,
    set_seed,
)
from research.training.baseline import DEFAULT_CHECKPOINT_DIR, load_model_from_checkpoint
from research.training.continual import DEFAULT_RESULTS_DIR
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    ProbeEpochPoint,
    run_plasticity_probe_experiment,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M11_RESULTS_DIR = PROJECT_ROOT / "results" / "milestone_11_20261129T100321Z_seed42"


def _load_m11_stage_curves(m11_raw_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(m11_raw_path.read_text(encoding="utf-8"))
    return raw["plasticity_probe"]["stage_comparisons"]


def _dicts_to_epoch_points(epoch_dicts: list[dict[str, Any]]) -> list[ProbeEpochPoint]:
    return [
        ProbeEpochPoint(
            epoch=int(d["epoch"]),
            train_loss=float(d["train_loss"]),
            train_accuracy=float(d["train_accuracy"]),
            train_metric_mode=str(d["train_metric_mode"]),
            online_train_loss=d["online_train_loss"],
            online_train_accuracy=d["online_train_accuracy"],
            test_loss=float(d["test_loss"]),
            test_accuracy=float(d["test_accuracy"]),
            train_duration_sec=float(d["train_duration_sec"]),
            eval_duration_sec=float(d["eval_duration_sec"]),
        )
        for d in epoch_dicts
    ]


def _run_budget_truncation_analysis(
    stage_dicts: list[dict[str, Any]],
    thresholds: tuple[float, ...] = (0.90, 0.95, 0.97),
) -> list[dict[str, Any]]:
    """Re-evaluate existing M11 stage curves under budgets B = 1..5."""
    rows: list[dict[str, Any]] = []
    for stage in stage_dicts:
        stage_idx = int(stage["stage_index"])
        exp_pts = _dicts_to_epoch_points(stage["experienced"]["epochs"])
        fresh_pts = _dicts_to_epoch_points(stage["fresh_reference"]["epochs"])
        max_b = len(exp_pts) - 1
        for budget in range(1, max_b + 1):
            comp = compare_probe_curves(
                exp_pts, fresh_pts, thresholds=thresholds, max_epoch=budget
            )
            rows.append(
                {
                    "stage_index": stage_idx,
                    "budget_epochs": budget,
                    "exp_final_acc": comp.experienced.final_accuracy,
                    "fresh_final_acc": comp.fresh_reference.final_accuracy,
                    "final_acc_gap_pp": comp.final_accuracy_gap_pp,
                    "exp_auc_acc": comp.experienced.auc_accuracy,
                    "fresh_auc_acc": comp.fresh_reference.auc_accuracy,
                    "auc_acc_gap_pp": comp.auc_accuracy_gap_pp,
                    "exp_post_start_mean_acc": comp.experienced.post_start_mean_accuracy,
                    "fresh_post_start_mean_acc": comp.fresh_reference.post_start_mean_accuracy,
                    "post_start_mean_gap_pp": comp.post_start_mean_accuracy_gap_pp,
                    "exp_learning_gain": comp.experienced.learning_gain_acc,
                    "fresh_learning_gain": comp.fresh_reference.learning_gain_acc,
                    "learning_gain_gap_pp": comp.learning_gain_gap_pp,
                    "exp_final_loss": comp.experienced.final_loss,
                    "fresh_final_loss": comp.fresh_reference.final_loss,
                    "final_loss_gap": comp.final_loss_gap,
                }
            )
    return rows


def _run_sub_epoch_step_check(
    m11_raw: dict[str, Any],
    *,
    probe_task: Any,
    device: torch.device,
    eval_steps: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 938),
) -> tuple[list[dict[str, Any]], float]:
    """Run 1-epoch sub-step probe on M11 H0 & H4 checkpoints vs fresh seed=42."""
    probe_cfg = m11_raw["plasticity_probe"]["probe_configuration"]
    batch_size = int(probe_cfg["batch_size"])
    test_batch_size = int(probe_cfg["test_batch_size"])
    lr = float(probe_cfg["learning_rate"])
    probe_seed = int(probe_cfg["probe_seed"])
    ckpts = m11_raw["checkpoint_paths"]

    conditions: list[tuple[str, str | None]] = [
        ("m11_H0_checkpoint", ckpts[0]),
        ("m11_H4_checkpoint", ckpts[4]),
        ("fresh_seed42", None),
    ]

    all_rows: list[dict[str, Any]] = []
    total_sec = 0.0
    for label, ckpt_path in conditions:
        tr_loader, te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=probe_seed,
        )
        if ckpt_path is not None:
            model, _ = load_model_from_checkpoint(ckpt_path, device=device)
        else:
            set_seed(seed=42, deterministic=True, device=device)
            model = BaselineMLP(**m11_raw["model_config"])

        pts, sec = evaluate_sub_epoch_probe(
            model,
            tr_loader,
            te_loader,
            learning_rate=lr,
            eval_steps=eval_steps,
            device=device,
        )
        total_sec += sec
        for pt in pts:
            all_rows.append(
                {
                    "condition": label,
                    "step": pt.step,
                    "samples_seen": pt.samples_seen,
                    "test_accuracy": pt.test_accuracy,
                    "test_loss": pt.test_loss,
                }
            )
    return all_rows, total_sec


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 12 plasticity protocol validation & sensitivity suite."
    )
    parser.add_argument("--m11-results-dir", type=Path, default=DEFAULT_M11_RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return parser.parse_args(argv)


def run_milestone_12(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    device = resolve_device(args.device)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    m12_id = f"milestone_12_{stamp}_validation"
    out_dir = Path(args.results_dir) / m12_id
    out_dir.mkdir(parents=True, exist_ok=True)

    m11_raw_path = Path(args.m11_results_dir) / "raw_metrics.json"
    m11_raw = json.loads(m11_raw_path.read_text(encoding="utf-8"))
    m11_stages = m11_raw["plasticity_probe"]["stage_comparisons"]

    print("=" * 88)
    print(f"MILESTONE 12: PLASTICITY PROTOCOL VALIDATION & SENSITIVITY ({m12_id})")
    print("=" * 88)
    print(f"Git Commit    : {git_info['commit_hash']} | clean={git_info['working_tree_clean']}")
    print(f"Device        : {device}")
    print(f"M11 Reference : {m11_raw['experiment_id']}")
    print()

    overall_start = time.perf_counter()

    # 1. Phase 3: Budget Truncation Analysis on existing M11 data
    budget_rows = _run_budget_truncation_analysis(m11_stages)
    budget_csv = _write_csv(out_dir / "budget_sensitivity.csv", budget_rows)
    print("[Phase 3A] M11 Budget Truncation (mean final_acc_gap_pp across H0..H4):")
    for b in range(1, 6):
        gaps = [r["final_acc_gap_pp"] for r in budget_rows if r["budget_epochs"] == b]
        print(f"  Budget B={b} epoch(s): min={min(gaps):+.2f} pp, max={max(gaps):+.2f} pp, mean={np.mean(gaps):+.2f} pp")
    print()

    # Build shared MNIST history (seed=42) & dedicated M11 probe task (probe_seed=10042)
    hist_seq_5 = build_permuted_mnist(
        PermutedMNISTConfig(num_tasks=5, seed=42, data_dir=args.data_dir, normalize=True, download=True)
    )
    probe_task_ref = build_permuted_mnist_probe_task(
        hist_seq_5, probe_seed=10042, task_id="permuted_mnist_probe"
    )

    # 2. Phase 3: Sub-Epoch Step-Level Probe on M11 H0 & H4 checkpoints vs fresh seed=42
    sub_epoch_rows, sub_epoch_sec = _run_sub_epoch_step_check(
        m11_raw, probe_task=probe_task_ref, device=device
    )
    sub_epoch_csv = _write_csv(out_dir / "sub_epoch_probe.csv", sub_epoch_rows)
    print(f"[Phase 3B] Sub-Epoch Step Check within Epoch 1 (completed in {sub_epoch_sec:.2f}s):")
    for cond in ("m11_H0_checkpoint", "m11_H4_checkpoint", "fresh_seed42"):
        pts = [f"s{r['step']}={r['test_accuracy']:.2%}" for r in sub_epoch_rows if r["condition"] == cond]
        print(f"  {cond:<18}: " + " | ".join(pts))
    print()

    # 3. Phase 4 Sensitivity A: Reduced Capacity (hidden_dim=64, 5 tasks, seed=42)
    print("[Phase 4A] Running Capacity Sensitivity: hidden_dim=64 (5 tasks, seed=42)...")
    cfg_w64 = PlasticityProbeConfig(
        num_history_tasks=5,
        history_epochs_per_task=5,
        history_seed=42,
        probe_seed=10042,
        probe_epochs=5,
        fresh_init_seed=42,
        fresh_seed_mode="fixed",
        hidden_dim=64,
        device=str(device),
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )
    res_w64 = run_plasticity_probe_experiment(
        hist_seq_5, probe_task_ref, cfg_w64, experiment_prefix="milestone_12_width64", verbose=False
    )
    print(
        f"  Completed {res_w64.experiment_id}: hist_seen_mean="
        f"{np.mean(res_w64.history_result.accuracy_matrix[-1]):.2%}, "
        f"H4_probe_gap={res_w64.stage_comparisons[-1].final_accuracy_gap_pp:+.2f} pp"
    )
    print()

    # 4. Phase 4 Sensitivity B: Extended History Exposure (10 tasks, probing stages 0, 4, 9)
    print("[Phase 4B] Running Extended History Sensitivity: 10 tasks (hidden_dim=256, probing H0, H4, H9)...")
    hist_seq_10 = build_permuted_mnist(
        PermutedMNISTConfig(num_tasks=10, seed=42, data_dir=args.data_dir, normalize=True, download=True)
    )
    probe_task_10 = build_permuted_mnist_probe_task(
        hist_seq_10, probe_seed=10042, task_id="permuted_mnist_probe"
    )
    cfg_h10 = PlasticityProbeConfig(
        num_history_tasks=10,
        history_epochs_per_task=5,
        history_seed=42,
        probe_seed=10042,
        probe_epochs=5,
        fresh_init_seed=42,
        fresh_seed_mode="fixed",
        hidden_dim=256,
        probe_stage_indices=(0, 4, 9),
        device=str(device),
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )
    res_h10 = run_plasticity_probe_experiment(
        hist_seq_10, probe_task_10, cfg_h10, experiment_prefix="milestone_12_hist10", verbose=False
    )
    print(
        f"  Completed {res_h10.experiment_id}: hist_seen_mean="
        f"{np.mean(res_h10.history_result.accuracy_matrix[-1]):.2%}, "
        f"H9_probe_gap={res_h10.stage_comparisons[-1].final_accuracy_gap_pp:+.2f} pp"
    )
    print()

    # Build sensitivity comparison CSV
    sensitivity_rows: list[dict[str, Any]] = []
    for cond_name, stage_list in (
        ("m11_ref_w256_h5", m11_stages),
        ("sens_w64_h5", [c.to_serializable() for c in res_w64.stage_comparisons]),
        ("sens_w256_h10", [c.to_serializable() for c in res_h10.stage_comparisons]),
    ):
        for st in stage_list:
            exp_pts = _dicts_to_epoch_points(st["experienced"]["epochs"])
            fresh_pts = _dicts_to_epoch_points(st["fresh_reference"]["epochs"])
            m = compare_probe_curves(exp_pts, fresh_pts)
            sensitivity_rows.append(
                {
                    "condition": cond_name,
                    "stage_index": int(st["stage_index"]),
                    "exp_init_acc": m.experienced.initial_accuracy,
                    "exp_ep1_acc": exp_pts[1].test_accuracy,
                    "exp_final_acc": m.experienced.final_accuracy,
                    "exp_auc_acc": m.experienced.auc_accuracy,
                    "fresh_init_acc": m.fresh_reference.initial_accuracy,
                    "fresh_ep1_acc": fresh_pts[1].test_accuracy,
                    "fresh_final_acc": m.fresh_reference.final_accuracy,
                    "fresh_auc_acc": m.fresh_reference.auc_accuracy,
                    "ep1_gap_pp": m.epoch_1_accuracy_gap_pp,
                    "final_gap_pp": m.final_accuracy_gap_pp,
                    "auc_gap_pp": m.auc_accuracy_gap_pp,
                    "post_start_mean_gap_pp": m.post_start_mean_accuracy_gap_pp,
                    "gain_gap_pp": m.learning_gain_gap_pp,
                    "final_loss_gap": m.final_loss_gap,
                }
            )
    sensitivity_csv = _write_csv(out_dir / "sensitivity_comparison.csv", sensitivity_rows)

    # 5. Phase 5 Multi-Seed: Paired seeds (43, 44) combined with M11 seed=42 (n=3)
    print("[Phase 5] Running Multi-Seed Paired Runs (seeds=43, 44; paired with M11 seed=42)...")
    seed_stage_map: dict[int, list[dict[str, Any]]] = {42: m11_stages}
    seed_exp_ids: dict[int, str] = {42: m11_raw["experiment_id"]}

    for s in (43, 44):
        seq_s = build_permuted_mnist(
            PermutedMNISTConfig(num_tasks=5, seed=s, data_dir=args.data_dir, normalize=True, download=True)
        )
        # Keep the exact same M11 probe permutation (seed=10042) across all paired seeds.
        probe_s = build_permuted_mnist_probe_task(
            seq_s, probe_seed=10042, task_id="permuted_mnist_probe"
        )
        cfg_s = PlasticityProbeConfig(
            num_history_tasks=5,
            history_epochs_per_task=5,
            history_seed=s,
            probe_seed=10042,
            probe_epochs=5,
            fresh_init_seed=s,
            fresh_seed_mode="fixed",
            hidden_dim=256,
            device=str(device),
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
        )
        res_s = run_plasticity_probe_experiment(
            seq_s, probe_s, cfg_s, experiment_prefix="milestone_12_multiseed", verbose=False
        )
        seed_stage_map[s] = [c.to_serializable() for c in res_s.stage_comparisons]
        seed_exp_ids[s] = res_s.experiment_id
        print(
            f"  Seed {s} ({res_s.experiment_id}): H4_final_gap="
            f"{res_s.stage_comparisons[-1].final_accuracy_gap_pp:+.2f} pp"
        )
    print()

    # Aggregate paired statistics across seeds (42, 43, 44) at each stage 0..4
    multiseed_rows: list[dict[str, Any]] = []
    multiseed_json: list[dict[str, Any]] = []
    for stage_idx in range(5):
        exp_finals, fresh_finals = [], []
        exp_aucs, fresh_aucs = [], []
        exp_ep1s, fresh_ep1s = [], []
        exp_gains, fresh_gains = [], []
        exp_losses, fresh_losses = [], []

        for s in (42, 43, 44):
            st = seed_stage_map[s][stage_idx]
            exp_pts = _dicts_to_epoch_points(st["experienced"]["epochs"])
            fresh_pts = _dicts_to_epoch_points(st["fresh_reference"]["epochs"])
            comp = compare_probe_curves(exp_pts, fresh_pts)
            exp_finals.append(100.0 * comp.experienced.final_accuracy)
            fresh_finals.append(100.0 * comp.fresh_reference.final_accuracy)
            exp_aucs.append(100.0 * comp.experienced.auc_accuracy)
            fresh_aucs.append(100.0 * comp.fresh_reference.auc_accuracy)
            exp_ep1s.append(100.0 * exp_pts[1].test_accuracy)
            fresh_ep1s.append(100.0 * fresh_pts[1].test_accuracy)
            exp_gains.append(100.0 * comp.experienced.learning_gain_acc)
            fresh_gains.append(100.0 * comp.fresh_reference.learning_gain_acc)
            exp_losses.append(comp.experienced.final_loss)
            fresh_losses.append(comp.fresh_reference.final_loss)

        p_final = summarize_paired_differences(exp_finals, fresh_finals)
        p_auc = summarize_paired_differences(exp_aucs, fresh_aucs)
        p_ep1 = summarize_paired_differences(exp_ep1s, fresh_ep1s)
        p_gain = summarize_paired_differences(exp_gains, fresh_gains)
        p_loss = summarize_paired_differences(exp_losses, fresh_losses)

        stage_block = {
            "stage_index": stage_idx,
            "seeds": [42, 43, 44],
            "final_accuracy_pct": p_final.to_serializable(),
            "auc_accuracy_pct": p_auc.to_serializable(),
            "epoch1_accuracy_pct": p_ep1.to_serializable(),
            "learning_gain_pct": p_gain.to_serializable(),
            "final_loss": p_loss.to_serializable(),
        }
        multiseed_json.append(stage_block)

        for metric_name, stat_obj in (
            ("final_accuracy_pct", p_final),
            ("auc_accuracy_pct", p_auc),
            ("epoch1_accuracy_pct", p_ep1),
            ("learning_gain_pct", p_gain),
            ("final_loss", p_loss),
        ):
            d = stat_obj.diff_stats
            multiseed_rows.append(
                {
                    "stage_index": stage_idx,
                    "metric": metric_name,
                    "n": stat_obj.n,
                    "exp_mean": stat_obj.experienced_stats.mean,
                    "exp_std": stat_obj.experienced_stats.std,
                    "fresh_mean": stat_obj.fresh_stats.mean,
                    "fresh_std": stat_obj.fresh_stats.std,
                    "diff_mean": d.mean,
                    "diff_std": d.std,
                    "diff_ci95_lower": d.ci95_lower,
                    "diff_ci95_upper": d.ci95_upper,
                    "paired_t": stat_obj.paired_t_statistic,
                }
            )

    multiseed_csv = _write_csv(out_dir / "multiseed_paired_summary.csv", multiseed_rows)

    total_elapsed = time.perf_counter() - overall_start
    raw_report = {
        "experiment_id": m12_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "git_reproducibility": git_info,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "device": str(device),
            "device_info": get_device_info(),
        },
        "source_experiments": {
            "m11_baseline_seed42": m11_raw["experiment_id"],
            "sensitivity_width64": res_w64.experiment_id,
            "sensitivity_history10": res_h10.experiment_id,
            "multiseed_runs": seed_exp_ids,
        },
        "phase3_budget_truncation": budget_rows,
        "phase3_sub_epoch_probe": {
            "duration_sec": sub_epoch_sec,
            "rows": sub_epoch_rows,
        },
        "phase4_sensitivity": {
            "width64_results_dir": res_w64.results_dir,
            "history10_results_dir": res_h10.results_dir,
            "comparison_rows": sensitivity_rows,
        },
        "phase5_multiseed_paired_n3": multiseed_json,
        "generated_csvs": {
            "budget_sensitivity_csv": str(budget_csv),
            "sub_epoch_probe_csv": str(sub_epoch_csv),
            "sensitivity_comparison_csv": str(sensitivity_csv),
            "multiseed_paired_summary_csv": str(multiseed_csv),
        },
        "total_elapsed_sec": total_elapsed,
    }
    (out_dir / "raw_metrics.json").write_text(
        json.dumps(raw_report, indent=2) + "\n", encoding="utf-8"
    )

    print("[Phase 5] Paired Multi-Seed Summary (n=3 seeds: 42, 43, 44; Exp - Fresh):")
    for block in multiseed_json:
        st = block["stage_index"]
        f_d = block["final_accuracy_pct"]["paired_diff_exp_minus_fresh"]
        a_d = block["auc_accuracy_pct"]["paired_diff_exp_minus_fresh"]
        e1_d = block["epoch1_accuracy_pct"]["paired_diff_exp_minus_fresh"]
        print(
            f"  Stage H{st}: ep1_gap={e1_d['mean']:+.2f}±{e1_d['std']:.2f} pp | "
            f"auc_gap={a_d['mean']:+.2f}±{a_d['std']:.2f} pp | "
            f"final_gap={f_d['mean']:+.2f}±{f_d['std']:.2f} pp "
            f"(95% CI [{f_d['ci95_lower']:+.2f}, {f_d['ci95_upper']:+.2f}])"
        )
    print()
    print(f"Milestone 12 total elapsed: {total_elapsed:.2f}s")
    print(f"Milestone 12 results dir  : {out_dir}")


if __name__ == "__main__":
    run_milestone_12()
