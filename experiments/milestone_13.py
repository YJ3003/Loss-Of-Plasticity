"""Milestone 13 experiment: bounded plasticity benchmark calibration study.

Executes controlled single-seed (seed=42) pilots across three pre-selected candidates:
1. Candidate A: Extended Permuted MNIST (20 tasks, SGD lr=0.05, hidden_dim=256),
   probing checkpoints H0, H4, H9, H14, H19 on permuted_mnist_probe (probe_seed=10042).
2. Candidate B: Label-Permuted MNIST (10 tasks, SGD lr=0.05, hidden_dim=256),
   probing checkpoints H0, H4, H9 on label_permuted_mnist_probe (probe_seed=20042).
3. Candidate C: Optimizer Factor on 10-task Permuted MNIST (Adam lr=0.001, hidden_dim=256),
   probing checkpoints H0, H4, H9 on permuted_mnist_probe (probe_seed=10042).

Includes 1-epoch sub-epoch step curves for each candidate and anchors Candidates B
and C against Milestone 12's 10-task Permuted MNIST SGD baseline (when present).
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
)
from research.datasets.label_permuted_mnist import (
    LabelPermutedMNISTConfig,
    build_label_permuted_mnist,
    build_label_permuted_mnist_probe_task,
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
DEFAULT_M12_HIST10_DIR = (
    PROJECT_ROOT / "results" / "milestone_12_hist10_20261129T114642Z_seed42"
)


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


def _extract_candidate_rows(
    candidate_label: str,
    raw_summary_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads(raw_summary_path.read_text(encoding="utf-8"))
    probe_block = raw["plasticity_probe"]
    cfg = probe_block["probe_configuration"]
    opt_name = str(cfg.get("optimizer_name", "sgd"))
    lr = float(cfg["learning_rate"])
    hidden_dim = int(cfg["hidden_dim"])
    num_tasks = int(cfg["num_history_tasks"])
    seen_mean = float(raw["final_seen_tasks_mean_accuracy"])
    forgetting = float(raw["forgetting"]["mean_forgetting_prior_tasks"])
    total_sec = float(raw["total_elapsed_time_sec"])
    probe_sec = float(probe_block["total_probe_time_sec"])

    meta = {
        "candidate": candidate_label,
        "experiment_id": str(raw["experiment_id"]),
        "benchmark": str(probe_block["probe_task_metadata"]["metadata"]["benchmark"]),
        "num_history_tasks": num_tasks,
        "hidden_dim": hidden_dim,
        "optimizer_name": opt_name,
        "learning_rate": lr,
        "history_seen_mean_pct": 100.0 * seen_mean,
        "history_prior_forgetting_pct": 100.0 * forgetting,
        "total_elapsed_sec": total_sec,
        "total_probe_time_sec": probe_sec,
        "history_only_time_sec": total_sec - probe_sec,
    }

    rows: list[dict[str, Any]] = []
    for comp_dict in probe_block["stage_comparisons"]:
        stage_idx = int(comp_dict["stage_index"])
        exp_pts = _dicts_to_epoch_points(comp_dict["experienced"]["epochs"])
        fresh_pts = _dicts_to_epoch_points(comp_dict["fresh_reference"]["epochs"])
        metrics = compare_probe_curves(exp_pts, fresh_pts, thresholds=(0.90, 0.95, 0.97))

        rows.append(
            {
                "candidate": candidate_label,
                "experiment_id": str(raw["experiment_id"]),
                "optimizer_name": opt_name,
                "learning_rate": lr,
                "num_history_tasks": num_tasks,
                "stage_index": stage_idx,
                "history_seen_mean_pct": 100.0 * seen_mean,
                "history_forgetting_pct": 100.0 * forgetting,
                "exp_init_acc": metrics.experienced.initial_accuracy,
                "exp_init_loss": metrics.experienced.initial_loss,
                "exp_ep1_acc": float(exp_pts[1].test_accuracy),
                "exp_final_acc": metrics.experienced.final_accuracy,
                "exp_auc_acc": metrics.experienced.auc_accuracy,
                "exp_post_start_mean_acc": metrics.experienced.post_start_mean_accuracy,
                "exp_final_loss": metrics.experienced.final_loss,
                "fresh_init_acc": metrics.fresh_reference.initial_accuracy,
                "fresh_init_loss": metrics.fresh_reference.initial_loss,
                "fresh_ep1_acc": float(fresh_pts[1].test_accuracy),
                "fresh_final_acc": metrics.fresh_reference.final_accuracy,
                "fresh_auc_acc": metrics.fresh_reference.auc_accuracy,
                "fresh_post_start_mean_acc": metrics.fresh_reference.post_start_mean_accuracy,
                "fresh_final_loss": metrics.fresh_reference.final_loss,
                "ep1_gap_pp": metrics.epoch_1_accuracy_gap_pp,
                "final_gap_pp": metrics.final_accuracy_gap_pp,
                "auc_gap_pp": metrics.auc_accuracy_gap_pp,
                "post_start_mean_gap_pp": metrics.post_start_mean_accuracy_gap_pp,
                "gain_gap_pp": metrics.learning_gain_gap_pp,
                "final_loss_gap": metrics.final_loss_gap,
                "exp_ep_to_0.95": metrics.experienced.epochs_to_thresholds["0.95"],
                "fresh_ep_to_0.95": metrics.fresh_reference.epochs_to_thresholds["0.95"],
                "exp_ep_to_0.97": metrics.experienced.epochs_to_thresholds["0.97"],
                "fresh_ep_to_0.97": metrics.fresh_reference.epochs_to_thresholds["0.97"],
            }
        )
    return meta, rows


def _run_candidate_sub_epoch(
    candidate_label: str,
    summary_path: Path,
    probe_task: Any,
    stage_indices: tuple[int, ...],
    *,
    device: torch.device,
    eval_steps: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 938),
) -> tuple[list[dict[str, Any]], float]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    probe_cfg = summary["plasticity_probe"]["probe_configuration"]
    batch_size = int(probe_cfg["batch_size"])
    test_batch_size = int(probe_cfg["test_batch_size"])
    lr = float(probe_cfg["learning_rate"])
    opt_name = str(probe_cfg.get("optimizer_name", "sgd"))
    probe_seed = int(probe_cfg["probe_seed"])
    fresh_seed = int(probe_cfg["fresh_init_seed"])
    ckpts = summary["checkpoint_paths"]
    model_cfg = {
        "input_dim": 784,
        "hidden_dim": int(probe_cfg["hidden_dim"]),
        "output_dim": 10,
    }

    conditions: list[tuple[str, str | None]] = [
        (f"H{idx}", ckpts[idx]) for idx in stage_indices
    ]
    conditions.append((f"fresh_seed{fresh_seed}", None))

    rows: list[dict[str, Any]] = []
    total_sec = 0.0
    for cond_name, ckpt_path in conditions:
        tr_loader, te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=probe_seed,
        )
        if ckpt_path is not None:
            model, loaded_payload = load_model_from_checkpoint(ckpt_path, device=device)
            del loaded_payload
        else:
            set_seed(seed=fresh_seed, deterministic=True, device=device)
            model = BaselineMLP(**model_cfg)

        pts, sec = evaluate_sub_epoch_probe(
            model,
            tr_loader,
            te_loader,
            learning_rate=lr,
            optimizer_name=opt_name,
            eval_steps=eval_steps,
            device=device,
        )
        total_sec += sec
        for pt in pts:
            rows.append(
                {
                    "candidate": candidate_label,
                    "optimizer_name": opt_name,
                    "learning_rate": lr,
                    "condition": cond_name,
                    "step": pt.step,
                    "samples_seen": pt.samples_seen,
                    "test_accuracy": pt.test_accuracy,
                    "test_loss": pt.test_loss,
                }
            )
    return rows, total_sec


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
        description="Run Milestone 13 plasticity benchmark calibration study."
    )
    parser.add_argument("--m12-hist10-dir", type=Path, default=DEFAULT_M12_HIST10_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    return parser.parse_args(argv)


def run_milestone_13(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    device = resolve_device(args.device)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    m13_id = f"milestone_13_{stamp}_calibration"
    out_dir = Path(args.results_dir) / m13_id
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_start = time.perf_counter()

    print("=" * 92)
    print(f"MILESTONE 13: PLASTICITY BENCHMARK CALIBRATION ({m13_id})")
    print("=" * 92)
    print(f"Git Commit : {git_info['commit_hash']} | clean={git_info['working_tree_clean']}")
    print(f"Device     : {device}")
    print()

    # ------------------------------------------------------------------
    # Candidate A: Extended Permuted MNIST (20 tasks, SGD lr=0.05)
    # ------------------------------------------------------------------
    print("[Pilot 1 / Candidate A] Extended Permuted MNIST (20 tasks, SGD lr=0.05, probing H0,H4,H9,H14,H19)...")
    seq_a = build_permuted_mnist(
        PermutedMNISTConfig(
            num_tasks=20,
            seed=42,
            data_dir=args.data_dir,
            normalize=True,
            download=True,
        )
    )
    probe_a = build_permuted_mnist_probe_task(
        seq_a, probe_seed=10042, task_id="permuted_mnist_probe"
    )
    res_a = run_plasticity_probe_experiment(
        history_sequence=seq_a,
        probe_task=probe_a,
        config=PlasticityProbeConfig(
            num_history_tasks=20,
            history_epochs_per_task=5,
            history_seed=42,
            probe_seed=10042,
            probe_epochs=5,
            fresh_init_seed=42,
            fresh_seed_mode="fixed",
            batch_size=64,
            test_batch_size=256,
            learning_rate=0.05,
            optimizer_name="sgd",
            hidden_dim=256,
            device=args.device,
            probe_stage_indices=(0, 4, 9, 14, 19),
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
        ),
        experiment_prefix="milestone_13_candA_perm20_sgd",
        repo_dir=PROJECT_ROOT,
        verbose=False,
    )
    meta_a, rows_a = _extract_candidate_rows(
        "candA_perm20_sgd", Path(res_a.results_dir) / "summary.json"
    )
    sub_a, sub_a_sec = _run_candidate_sub_epoch(
        "candA_perm20_sgd",
        Path(res_a.results_dir) / "summary.json",
        probe_a,
        (0, 9, 19),
        device=device,
    )
    print(
        f"  Completed {res_a.experiment_id}: hist_seen={meta_a['history_seen_mean_pct']:.2f}%, "
        f"forget={meta_a['history_prior_forgetting_pct']:.2f}%, "
        f"H19_final_gap={rows_a[-1]['final_gap_pp']:+.2f} pp, "
        f"elapsed={meta_a['total_elapsed_sec']:.1f}s (sub_epoch={sub_a_sec:.1f}s)"
    )

    # ------------------------------------------------------------------
    # Candidate B: Label-Permuted MNIST (10 tasks, SGD lr=0.05)
    # ------------------------------------------------------------------
    print("[Pilot 2 / Candidate B] Label-Permuted MNIST (10 tasks, SGD lr=0.05, probing H0,H4,H9)...")
    seq_b = build_label_permuted_mnist(
        LabelPermutedMNISTConfig(
            num_tasks=10,
            seed=42,
            data_dir=args.data_dir,
            normalize=True,
            download=True,
        )
    )
    probe_b = build_label_permuted_mnist_probe_task(
        seq_b, probe_seed=20042, task_id="label_permuted_mnist_probe"
    )
    res_b = run_plasticity_probe_experiment(
        history_sequence=seq_b,
        probe_task=probe_b,
        config=PlasticityProbeConfig(
            num_history_tasks=10,
            history_epochs_per_task=5,
            history_seed=42,
            probe_seed=20042,
            probe_epochs=5,
            fresh_init_seed=42,
            fresh_seed_mode="fixed",
            batch_size=64,
            test_batch_size=256,
            learning_rate=0.05,
            optimizer_name="sgd",
            hidden_dim=256,
            device=args.device,
            probe_stage_indices=(0, 4, 9),
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
        ),
        experiment_prefix="milestone_13_candB_labelperm10_sgd",
        repo_dir=PROJECT_ROOT,
        verbose=False,
    )
    meta_b, rows_b = _extract_candidate_rows(
        "candB_labelperm10_sgd", Path(res_b.results_dir) / "summary.json"
    )
    sub_b, sub_b_sec = _run_candidate_sub_epoch(
        "candB_labelperm10_sgd",
        Path(res_b.results_dir) / "summary.json",
        probe_b,
        (0, 4, 9),
        device=device,
    )
    print(
        f"  Completed {res_b.experiment_id}: hist_seen={meta_b['history_seen_mean_pct']:.2f}%, "
        f"forget={meta_b['history_prior_forgetting_pct']:.2f}%, "
        f"H9_final_gap={rows_b[-1]['final_gap_pp']:+.2f} pp, "
        f"elapsed={meta_b['total_elapsed_sec']:.1f}s (sub_epoch={sub_b_sec:.1f}s)"
    )

    # ------------------------------------------------------------------
    # Candidate C: Optimizer Factor — 10-task Permuted MNIST with Adam(lr=0.001)
    # ------------------------------------------------------------------
    print("[Pilot 3 / Candidate C] Permuted MNIST + Adam (10 tasks, lr=0.001, probing H0,H4,H9)...")
    seq_c = build_permuted_mnist(
        PermutedMNISTConfig(
            num_tasks=10,
            seed=42,
            data_dir=args.data_dir,
            normalize=True,
            download=True,
        )
    )
    probe_c = build_permuted_mnist_probe_task(
        seq_c, probe_seed=10042, task_id="permuted_mnist_probe"
    )
    res_c = run_plasticity_probe_experiment(
        history_sequence=seq_c,
        probe_task=probe_c,
        config=PlasticityProbeConfig(
            num_history_tasks=10,
            history_epochs_per_task=5,
            history_seed=42,
            probe_seed=10042,
            probe_epochs=5,
            fresh_init_seed=42,
            fresh_seed_mode="fixed",
            batch_size=64,
            test_batch_size=256,
            learning_rate=0.001,
            optimizer_name="adam",
            hidden_dim=256,
            device=args.device,
            probe_stage_indices=(0, 4, 9),
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
        ),
        experiment_prefix="milestone_13_candC_perm10_adam",
        repo_dir=PROJECT_ROOT,
        verbose=False,
    )
    meta_c, rows_c = _extract_candidate_rows(
        "candC_perm10_adam", Path(res_c.results_dir) / "summary.json"
    )
    sub_c, sub_c_sec = _run_candidate_sub_epoch(
        "candC_perm10_adam",
        Path(res_c.results_dir) / "summary.json",
        probe_c,
        (0, 4, 9),
        device=device,
    )
    print(
        f"  Completed {res_c.experiment_id}: hist_seen={meta_c['history_seen_mean_pct']:.2f}%, "
        f"forget={meta_c['history_prior_forgetting_pct']:.2f}%, "
        f"H9_final_gap={rows_c[-1]['final_gap_pp']:+.2f} pp, "
        f"elapsed={meta_c['total_elapsed_sec']:.1f}s (sub_epoch={sub_c_sec:.1f}s)"
    )

    # Anchor against M12 10-task Permuted MNIST SGD baseline if available on disk.
    candidate_metas = [meta_a, meta_b, meta_c]
    all_rows = [*rows_a, *rows_b, *rows_c]
    m12_hist10_summary = Path(args.m12_hist10_dir) / "summary.json"
    if m12_hist10_summary.exists():
        meta_ref, rows_ref = _extract_candidate_rows("m12_ref_perm10_sgd", m12_hist10_summary)
        candidate_metas.insert(0, meta_ref)
        all_rows = [*rows_ref, *all_rows]

    all_sub_rows = [*sub_a, *sub_b, *sub_c]
    cand_csv = _write_csv(out_dir / "candidate_comparison.csv", all_rows)
    sub_csv = _write_csv(out_dir / "sub_epoch_candidates.csv", all_sub_rows)

    total_elapsed = time.perf_counter() - overall_start
    payload = {
        "experiment_id": m13_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "git_reproducibility": git_info,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "executable": sys.executable,
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "device": str(device),
            "device_info": get_device_info(),
        },
        "source_experiments": {
            "m12_ref_perm10_sgd": (
                meta_ref["experiment_id"] if m12_hist10_summary.exists() else None
            ),
            "candA_perm20_sgd": res_a.experiment_id,
            "candB_labelperm10_sgd": res_b.experiment_id,
            "candC_perm10_adam": res_c.experiment_id,
        },
        "candidate_summaries": candidate_metas,
        "candidate_stage_rows": all_rows,
        "sub_epoch_rows": all_sub_rows,
        "sub_epoch_timings_sec": {
            "candA_perm20_sgd": sub_a_sec,
            "candB_labelperm10_sgd": sub_b_sec,
            "candC_perm10_adam": sub_c_sec,
        },
        "generated_csvs": {
            "candidate_comparison_csv": str(cand_csv),
            "sub_epoch_candidates_csv": str(sub_csv),
        },
        "total_elapsed_sec": total_elapsed,
    }
    raw_path = out_dir / "raw_metrics.json"
    raw_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print()
    print("-" * 92)
    print(f"Milestone 13 total elapsed : {total_elapsed:.2f}s")
    print(f"Milestone 13 results dir   : {out_dir}")


if __name__ == "__main__":
    run_milestone_13()
