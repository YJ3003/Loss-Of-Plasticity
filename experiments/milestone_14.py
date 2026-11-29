"""Milestone 14 experiment: confirmatory multi-seed plasticity & neuron correlates.

Implements:
- Deterministic 7-source decoupled replicate seed derivation (`derive_replicate_seed_plan`).
- Confirmatory 5-replicate Adam (lr=0.001) and matched 5-replicate SGD (lr=0.05) runs
  on 10-task Permuted MNIST (BaselineMLP 784 -> 256 -> 10, probing H0, H4, H9).
- Complete M13 sub-epoch Epoch-1 checkpoints (steps 0, 25, 50, 100, 200, 400, 938).
- Strictly observational M10 + parameter-norm + similarity neuron diagnostics on H0, H4, H9
  checkpoints across both current-task and unseen-probe 1,000-sample subsets.
- Complete replicate-level parametric, exact sign-flip, bootstrap, stage-trend,
  Adam-vs-SGD, and exploratory neuron-plasticity correlation analyses.

Supports phased execution (`--phase adam`, `--phase sgd`, `--phase analyze`, or `--phase all`)
into a persistent `--bundle-dir` so long runs checkpoint cleanly between conditions.
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import torchvision

from research.analysis.neuron_diagnostics import (
    DiagnosticConfig,
    collect_hidden_activations,
    compute_neuron_diagnostics,
    compute_parameter_and_similarity_diagnostics,
    sample_diagnostic_indices,
)
from research.analysis.plasticity_metrics import (
    compare_probe_curves,
    compute_pearson_and_spearman,
    evaluate_sub_epoch_probe,
    run_confirmatory_paired_analysis,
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
M14_MASTER_SEED: int = 14_000
M14_DEFAULT_PROBES: tuple[int, ...] = (0, 4, 9)
M14_EVAL_STEPS: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 938)
M14_DIAGNOSTIC_THRESHOLDS: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05)


@dataclass(frozen=True)
class ReplicateSeedSpec:
    """Independent seed tuple separating all stochastic sources for one replicate."""

    replicate_index: int
    master_seed: int
    history_model_init_seed: int
    history_perm_seed: int
    history_data_order_seed: int
    probe_perm_seed: int
    probe_shuffle_seed: int
    fresh_init_seed: int

    def to_serializable(self) -> dict[str, int]:
        return {k: int(v) for k, v in asdict(self).items()}


def derive_replicate_seed_plan(
    *,
    num_replicates: int = 5,
    master_seed: int = M14_MASTER_SEED,
) -> tuple[ReplicateSeedSpec, ...]:
    """Deterministically derive independent replicate seed specs avoiding prior M9-M13 seeds."""
    if isinstance(num_replicates, bool) or num_replicates < 1:
        raise ValueError(f"num_replicates must be >= 1, got {num_replicates!r}.")
    if isinstance(master_seed, bool) or master_seed < 0:
        raise ValueError(f"master_seed must be non-negative int, got {master_seed!r}.")

    reserved = {42, 43, 44, 10042, 20042}
    specs: list[ReplicateSeedSpec] = []
    used: set[int] = set(reserved)

    def _draw_unique(rep: int, tag: int) -> int:
        salt = 0
        while True:
            rng = np.random.default_rng(np.random.SeedSequence([master_seed, rep, tag, salt]))
            val = int(rng.integers(100_000, 999_999_999))
            if val not in used:
                used.add(val)
                return val
            salt += 1

    for rep in range(1, num_replicates + 1):
        specs.append(
            ReplicateSeedSpec(
                replicate_index=rep,
                master_seed=master_seed,
                history_model_init_seed=_draw_unique(rep, 1),
                history_perm_seed=_draw_unique(rep, 2),
                history_data_order_seed=_draw_unique(rep, 3),
                probe_perm_seed=_draw_unique(rep, 4),
                probe_shuffle_seed=_draw_unique(rep, 5),
                fresh_init_seed=_draw_unique(rep, 6),
            )
        )
    return tuple(specs)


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


def _run_replicate_sub_epoch(
    *,
    condition_label: str,
    replicate_index: int,
    summary: dict[str, Any],
    probe_task: Any,
    seed_spec: ReplicateSeedSpec,
    optimizer_name: str,
    learning_rate: float,
    stage_indices: tuple[int, ...],
    device: torch.device,
    eval_steps: tuple[int, ...] = M14_EVAL_STEPS,
) -> tuple[list[dict[str, Any]], float]:
    probe_cfg = summary["plasticity_probe"]["probe_configuration"]
    batch_size = int(probe_cfg["batch_size"])
    test_batch_size = int(probe_cfg["test_batch_size"])
    ckpts = summary["checkpoint_paths"]
    model_cfg = {
        "input_dim": 784,
        "hidden_dim": int(probe_cfg["hidden_dim"]),
        "output_dim": 10,
    }

    conditions: list[tuple[str, str | None]] = [(f"H{idx}", ckpts[idx]) for idx in stage_indices]
    conditions.append(("fresh", None))

    rows: list[dict[str, Any]] = []
    total_sec = 0.0
    for arm_name, ckpt_path in conditions:
        tr_loader, te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=seed_spec.probe_shuffle_seed,
        )
        if ckpt_path is not None:
            model, _ = load_model_from_checkpoint(ckpt_path, device=device)
        else:
            set_seed(seed=seed_spec.fresh_init_seed, deterministic=True, device=device)
            model = BaselineMLP(**model_cfg)

        pts, sec = evaluate_sub_epoch_probe(
            model,
            tr_loader,
            te_loader,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            eval_steps=eval_steps,
            device=device,
        )
        total_sec += sec
        for pt in pts:
            rows.append(
                {
                    "condition_group": condition_label,
                    "optimizer_name": optimizer_name,
                    "replicate": replicate_index,
                    "arm": arm_name,
                    "step": pt.step,
                    "samples_seen": pt.samples_seen,
                    "test_accuracy": pt.test_accuracy,
                    "test_loss": pt.test_loss,
                }
            )
    return rows, total_sec


def _collect_replicate_neuron_diagnostics(
    *,
    condition_label: str,
    replicate_index: int,
    experiment_id: str,
    history_sequence: Any,
    probe_task: Any,
    checkpoint_paths: tuple[str, ...],
    stage_indices: tuple[int, ...],
    device: torch.device,
    diag_output_dir: Path,
    diag_cfg: DiagnosticConfig = DiagnosticConfig(sample_size=1000, sampling_seed=42, dormancy_threshold=0.01),
) -> tuple[list[dict[str, Any]], float]:
    """Collect read-only M10 + weight/similarity diagnostics at H0, H4, H9."""
    diag_output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    total_diag_sec = 0.0

    for stage_idx in stage_indices:
        ckpt_path = checkpoint_paths[stage_idx]
        model, _ = load_model_from_checkpoint(ckpt_path, device=device)

        eval_targets = [
            ("current_task", history_sequence[stage_idx], stage_idx),
            ("unseen_probe", probe_task, 100),
        ]
        for eval_context, eval_task, sample_task_idx in eval_targets:
            diag_start = time.perf_counter()
            ds = eval_task.test_dataset
            indices = sample_diagnostic_indices(
                dataset_size=len(ds),
                sample_size=diag_cfg.sample_size,
                seed=diag_cfg.sampling_seed,
                task_index=sample_task_idx,
            )
            subset = torch.utils.data.Subset(ds, indices.tolist())
            loader = torch.utils.data.DataLoader(
                subset, batch_size=diag_cfg.batch_size, shuffle=False, num_workers=0
            )
            activations, act_sec = collect_hidden_activations(model, loader, device)
            _, layer_stats = compute_neuron_diagnostics(
                activations, dormancy_threshold=diag_cfg.dormancy_threshold
            )
            param_sim = compute_parameter_and_similarity_diagnostics(
                model, activations, dormancy_thresholds=M14_DIAGNOSTIC_THRESHOLDS
            )
            npz_path = diag_output_dir / f"{condition_label}_rep{replicate_index}_H{stage_idx}_{eval_context}.npz"
            np.savez_compressed(
                npz_path,
                activations=activations.astype(np.float32),
                sample_indices=indices.astype(np.int64),
            )
            elapsed = time.perf_counter() - diag_start
            total_diag_sec += elapsed

            cos_s = param_sim.cosine_similarity_summary
            pear_s = param_sim.pearson_correlation_summary
            d_thr = param_sim.dormancy_by_threshold
            rows.append(
                {
                    "condition_group": condition_label,
                    "replicate": replicate_index,
                    "experiment_id": experiment_id,
                    "stage_index": stage_idx,
                    "eval_context": eval_context,
                    "eval_task_id": eval_task.task_id,
                    "num_samples": len(indices),
                    "act_forward_sec": float(act_sec),
                    "diag_total_sec": float(elapsed),
                    "dormant_le_0_pct": float(d_thr["0"]["dormant_pct"]),
                    "dormant_le_0.001_pct": float(d_thr["0.001"]["dormant_pct"]),
                    "dormant_le_0.01_count": int(d_thr["0.01"]["dormant_count"]),
                    "dormant_le_0.01_pct": float(d_thr["0.01"]["dormant_pct"]),
                    "dormant_le_0.05_pct": float(d_thr["0.05"]["dormant_pct"]),
                    "mean_activation_rate": float(layer_stats.mean_activation_rate),
                    "median_activation_rate": float(layer_stats.median_activation_rate),
                    "mean_neuron_activation": float(layer_stats.mean_neuron_activation),
                    "fc1_norm_mean": float(param_sim.input_weight_norm_stats["mean"]),
                    "fc1_norm_p50": float(param_sim.input_weight_norm_stats["p50"]),
                    "fc1_norm_p90": float(param_sim.input_weight_norm_stats["p90"]),
                    "fc2_norm_mean": float(param_sim.output_weight_norm_stats["mean"]),
                    "fc2_norm_p50": float(param_sim.output_weight_norm_stats["p50"]),
                    "fc2_norm_p90": float(param_sim.output_weight_norm_stats["p90"]),
                    "fc1_bias_mean": float(param_sim.bias_stats["mean"]),
                    "fc1_bias_p50": float(param_sim.bias_stats["p50"]),
                    "cosine_mean_abs": cos_s["mean_abs"],
                    "cosine_p90_abs": cos_s["p90_abs"],
                    "cosine_frac_gt_0.8": cos_s["frac_abs_gt_0.8"],
                    "pearson_mean_abs": pear_s["mean_abs"],
                    "pearson_median_abs": pear_s["median_abs"],
                    "pearson_p90_abs": pear_s["p90_abs"],
                    "pearson_frac_gt_0.5": pear_s["frac_abs_gt_0.5"],
                    "pearson_nan_pairs": int(pear_s["nan_pairs"]),
                    "activation_effective_rank": float(param_sim.activation_effective_rank),
                    "zero_norm_neurons": int(param_sim.zero_norm_neuron_count),
                    "constant_neurons": int(param_sim.constant_neuron_count),
                    "activation_matrix_path": str(npz_path),
                }
            )
    return rows, total_diag_sec


def _execute_condition_replicates(
    *,
    condition_label: str,
    optimizer_name: str,
    learning_rate: float,
    seed_plan: tuple[ReplicateSeedSpec, ...],
    bundle_dir: Path,
    data_dir: Path,
    checkpoint_dir: Path,
    results_dir: Path,
    device_str: str,
) -> list[dict[str, Any]]:
    device = resolve_device(device_str)
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"replicates": {}, "failed_runs": []}

    group_entries: list[dict[str, Any]] = []
    for spec in seed_plan:
        key = f"{condition_label}_rep{spec.replicate_index}"
        existing = manifest["replicates"].get(key)
        if existing and existing.get("status") == "completed":
            print(f"[Skip] {key} already completed ({existing['experiment_id']}).")
            group_entries.append(existing)
            continue

        print(
            f"[Run {key}] optimizer={optimizer_name} lr={learning_rate} "
            f"perm_seed={spec.history_perm_seed} probe_perm={spec.probe_perm_seed} "
            f"probe_shuf={spec.probe_shuffle_seed} fresh_init={spec.fresh_init_seed}"
        )
        rep_start = time.perf_counter()
        try:
            history_seq = build_permuted_mnist(
                PermutedMNISTConfig(
                    num_tasks=10,
                    seed=spec.history_perm_seed,
                    data_dir=data_dir,
                    normalize=True,
                    download=True,
                )
            )
            probe_task = build_permuted_mnist_probe_task(
                history_seq,
                probe_seed=spec.probe_perm_seed,
                task_id="permuted_mnist_probe",
            )
            probe_res = run_plasticity_probe_experiment(
                history_sequence=history_seq,
                probe_task=probe_task,
                config=PlasticityProbeConfig(
                    num_history_tasks=10,
                    history_epochs_per_task=5,
                    history_seed=spec.history_data_order_seed,
                    history_model_init_seed=spec.history_model_init_seed,
                    history_perm_seed=spec.history_perm_seed,
                    history_data_order_seed=spec.history_data_order_seed,
                    probe_seed=spec.probe_perm_seed,
                    probe_shuffle_seed=spec.probe_shuffle_seed,
                    probe_epochs=5,
                    fresh_init_seed=spec.fresh_init_seed,
                    fresh_seed_mode="fixed",
                    batch_size=64,
                    test_batch_size=256,
                    learning_rate=learning_rate,
                    optimizer_name=optimizer_name,
                    hidden_dim=256,
                    device=device_str,
                    probe_stage_indices=M14_DEFAULT_PROBES,
                    data_dir=data_dir,
                    checkpoint_dir=checkpoint_dir,
                    results_dir=results_dir,
                ),
                experiment_prefix=f"milestone_14_{condition_label}_rep{spec.replicate_index}",
                repo_dir=PROJECT_ROOT,
                verbose=False,
            )
            summary_path = Path(probe_res.results_dir) / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            sub_rows, sub_sec = _run_replicate_sub_epoch(
                condition_label=condition_label,
                replicate_index=spec.replicate_index,
                summary=summary,
                probe_task=probe_task,
                seed_spec=spec,
                optimizer_name=optimizer_name,
                learning_rate=learning_rate,
                stage_indices=M14_DEFAULT_PROBES,
                device=device,
            )
            diag_rows, diag_sec = _collect_replicate_neuron_diagnostics(
                condition_label=condition_label,
                replicate_index=spec.replicate_index,
                experiment_id=probe_res.experiment_id,
                history_sequence=history_seq,
                probe_task=probe_task,
                checkpoint_paths=probe_res.history_result.checkpoint_paths,
                stage_indices=M14_DEFAULT_PROBES,
                device=device,
                diag_output_dir=bundle_dir / "diagnostics",
            )
            rep_total_sec = time.perf_counter() - rep_start
            entry = {
                "status": "completed",
                "condition_group": condition_label,
                "optimizer_name": optimizer_name,
                "learning_rate": learning_rate,
                "replicate_index": spec.replicate_index,
                "experiment_id": probe_res.experiment_id,
                "results_dir": probe_res.results_dir,
                "seed_spec": spec.to_serializable(),
                "sub_epoch_rows": sub_rows,
                "sub_epoch_duration_sec": float(sub_sec),
                "neuron_diagnostic_rows": diag_rows,
                "neuron_diagnostic_duration_sec": float(diag_sec),
                "replicate_wall_sec": float(rep_total_sec),
            }
            manifest["replicates"][key] = entry
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            group_entries.append(entry)
            h9_comp = probe_res.stage_comparisons[-1]
            h9_metrics = compare_probe_curves(
                h9_comp.experienced.epochs, h9_comp.fresh_reference.epochs
            )
            print(
                f"  Completed {probe_res.experiment_id}: seen={summary['final_seen_tasks_mean_accuracy']*100:.2f}%, "
                f"forget={summary['forgetting']['mean_forgetting_prior_tasks']*100:.2f}%, "
                f"H9_ep1_gap={h9_metrics.epoch_1_accuracy_gap_pp:+.2f} pp, "
                f"H9_final_gap={h9_metrics.final_accuracy_gap_pp:+.2f} pp "
                f"({rep_total_sec:.1f}s)"
            )
        except Exception as exc:
            manifest["failed_runs"].append(
                {
                    "key": key,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "seed_spec": spec.to_serializable(),
                    "error": repr(exc),
                }
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise
    return group_entries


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


def run_confirmatory_analysis(bundle_dir: Path) -> dict[str, Any]:
    """Aggregate all completed replicates in ``bundle_dir`` directly from raw outputs."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {bundle_dir}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replicates: dict[str, Any] = manifest.get("replicates", {})

    stage_rows: list[dict[str, Any]] = []
    sub_epoch_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []

    for key in sorted(replicates.keys()):
        entry = replicates[key]
        if entry.get("status") != "completed":
            continue
        cond_group = str(entry["condition_group"])
        rep_idx = int(entry["replicate_index"])
        opt_name = str(entry["optimizer_name"])
        lr = float(entry["learning_rate"])
        raw_path = Path(entry["results_dir"]) / "summary.json"
        raw = json.loads(raw_path.read_text(encoding="utf-8"))

        seen_mean = float(raw["final_seen_tasks_mean_accuracy"])
        prior_forget = float(raw["forgetting"]["mean_forgetting_prior_tasks"])
        hist_train_s = float(raw["total_train_time_sec"])
        hist_eval_s = float(raw["total_eval_time_sec"])
        probe_s = float(raw["plasticity_probe"]["total_probe_time_sec"])
        elapsed_s = float(raw["total_elapsed_time_sec"])
        sub_s = float(entry["sub_epoch_duration_sec"])
        diag_s = float(entry["neuron_diagnostic_duration_sec"])

        runtime_rows.append(
            {
                "condition_group": cond_group,
                "replicate": rep_idx,
                "experiment_id": entry["experiment_id"],
                "history_train_sec": hist_train_s,
                "history_eval_sec": hist_eval_s,
                "probe_total_sec": probe_s,
                "sub_epoch_sec": sub_s,
                "neuron_diag_sec": diag_s,
                "core_elapsed_sec": elapsed_s,
                "total_with_m14_extras_sec": float(entry["replicate_wall_sec"]),
            }
        )

        sub_epoch_rows.extend(entry.get("sub_epoch_rows", []))
        diag_rows.extend(entry.get("neuron_diagnostic_rows", []))

        for comp_dict in raw["plasticity_probe"]["stage_comparisons"]:
            st_idx = int(comp_dict["stage_index"])
            exp_pts = _dicts_to_epoch_points(comp_dict["experienced"]["epochs"])
            fresh_pts = _dicts_to_epoch_points(comp_dict["fresh_reference"]["epochs"])
            m = compare_probe_curves(exp_pts, fresh_pts, thresholds=(0.90, 0.95, 0.97))
            stage_rows.append(
                {
                    "condition_group": cond_group,
                    "optimizer_name": opt_name,
                    "learning_rate": lr,
                    "replicate": rep_idx,
                    "experiment_id": entry["experiment_id"],
                    "stage_index": st_idx,
                    "history_seen_mean_pct": 100.0 * seen_mean,
                    "history_prior_forgetting_pct": 100.0 * prior_forget,
                    "history_stage_acc_pct": 100.0 * float(raw["accuracy_matrix"][st_idx][st_idx]),
                    "exp_init_acc_pct": 100.0 * m.experienced.initial_accuracy,
                    "fresh_init_acc_pct": 100.0 * m.fresh_reference.initial_accuracy,
                    "exp_init_loss": m.experienced.initial_loss,
                    "fresh_init_loss": m.fresh_reference.initial_loss,
                    "exp_ep1_acc_pct": 100.0 * float(exp_pts[1].test_accuracy),
                    "fresh_ep1_acc_pct": 100.0 * float(fresh_pts[1].test_accuracy),
                    "ep1_gap_pp": m.epoch_1_accuracy_gap_pp,
                    "exp_auc_pct": 100.0 * m.experienced.auc_accuracy,
                    "fresh_auc_pct": 100.0 * m.fresh_reference.auc_accuracy,
                    "auc_gap_pp": m.auc_accuracy_gap_pp,
                    "exp_post_start_mean_pct": 100.0 * m.experienced.post_start_mean_accuracy,
                    "fresh_post_start_mean_pct": 100.0 * m.fresh_reference.post_start_mean_accuracy,
                    "post_start_mean_gap_pp": m.post_start_mean_accuracy_gap_pp,
                    "exp_final_acc_pct": 100.0 * m.experienced.final_accuracy,
                    "fresh_final_acc_pct": 100.0 * m.fresh_reference.final_accuracy,
                    "final_gap_pp": m.final_accuracy_gap_pp,
                    "exp_learning_gain_pct": 100.0 * m.experienced.learning_gain_acc,
                    "fresh_learning_gain_pct": 100.0 * m.fresh_reference.learning_gain_acc,
                    "learning_gain_gap_pp": m.learning_gain_gap_pp,
                    "exp_final_loss": m.experienced.final_loss,
                    "fresh_final_loss": m.fresh_reference.final_loss,
                    "final_loss_gap": m.final_loss_gap,
                    "exp_ep_to_0.95": m.experienced.epochs_to_thresholds["0.95"],
                    "fresh_ep_to_0.95": m.fresh_reference.epochs_to_thresholds["0.95"],
                    "exp_ep_to_0.97": m.experienced.epochs_to_thresholds["0.97"],
                    "fresh_ep_to_0.97": m.fresh_reference.epochs_to_thresholds["0.97"],
                }
            )

    # Statistical analysis per optimizer group and stage.
    groups = sorted({r["condition_group"] for r in stage_rows})
    metrics_to_test = [
        ("ep1_gap_pp", "exp_ep1_acc_pct", "fresh_ep1_acc_pct"),
        ("auc_gap_pp", "exp_auc_pct", "fresh_auc_pct"),
        ("post_start_mean_gap_pp", "exp_post_start_mean_pct", "fresh_post_start_mean_pct"),
        ("final_gap_pp", "exp_final_acc_pct", "fresh_final_acc_pct"),
        ("final_loss_gap", "exp_final_loss", "fresh_final_loss"),
        ("learning_gain_gap_pp", "exp_learning_gain_pct", "fresh_learning_gain_pct"),
    ]

    confirmatory_stats: dict[str, Any] = {}
    for grp in groups:
        grp_stats: dict[str, Any] = {"stages": {}, "stage_progression": {}}
        for st_idx in M14_DEFAULT_PROBES:
            st_rows = sorted(
                [r for r in stage_rows if r["condition_group"] == grp and r["stage_index"] == st_idx],
                key=lambda x: x["replicate"],
            )
            if not st_rows:
                continue
            st_block: dict[str, Any] = {
                "replicates": [r["replicate"] for r in st_rows],
            }
            for gap_key, exp_col, fresh_col in metrics_to_test:
                exp_vals = [float(r[exp_col]) for r in st_rows]
                fresh_vals = [float(r[fresh_col]) for r in st_rows]
                st_block[gap_key] = run_confirmatory_paired_analysis(
                    exp_vals, fresh_vals
                ).to_serializable()
            grp_stats["stages"][f"H{st_idx}"] = st_block

        # Within-replicate stage progression (H9 - H0, H9 - H4, H4 - H0) on primary metrics.
        reps_present = sorted({r["replicate"] for r in stage_rows if r["condition_group"] == grp})
        by_rep_stage = {
            (r["replicate"], r["stage_index"]): r
            for r in stage_rows
            if r["condition_group"] == grp
        }
        if all((rep, s) in by_rep_stage for rep in reps_present for s in M14_DEFAULT_PROBES):
            for metric_key in ("ep1_gap_pp", "auc_gap_pp", "post_start_mean_gap_pp", "final_gap_pp", "final_loss_gap"):
                h0_v = [float(by_rep_stage[(rep, 0)][metric_key]) for rep in reps_present]
                h4_v = [float(by_rep_stage[(rep, 4)][metric_key]) for rep in reps_present]
                h9_v = [float(by_rep_stage[(rep, 9)][metric_key]) for rep in reps_present]
                grp_stats["stage_progression"][metric_key] = {
                    "H4_minus_H0": run_confirmatory_paired_analysis(h4_v, h0_v).to_serializable(),
                    "H9_minus_H4": run_confirmatory_paired_analysis(h9_v, h4_v).to_serializable(),
                    "H9_minus_H0": run_confirmatory_paired_analysis(h9_v, h0_v).to_serializable(),
                }
        confirmatory_stats[grp] = grp_stats

    # Cross-optimizer paired-by-replicate comparison (Adam - SGD) if both groups completed.
    adam_vs_sgd: dict[str, Any] = {}
    if "adam" in groups and "sgd" in groups:
        adam_reps = {
            (r["replicate"], r["stage_index"]): r
            for r in stage_rows
            if r["condition_group"] == "adam"
        }
        sgd_reps = {
            (r["replicate"], r["stage_index"]): r
            for r in stage_rows
            if r["condition_group"] == "sgd"
        }
        matched_reps = sorted(
            {rep for (rep, _) in adam_reps.keys()} & {rep for (rep, _) in sgd_reps.keys()}
        )
        for st_idx in M14_DEFAULT_PROBES:
            if all((rep, st_idx) in adam_reps and (rep, st_idx) in sgd_reps for rep in matched_reps):
                st_cmp: dict[str, Any] = {}
                for gap_key in ("ep1_gap_pp", "auc_gap_pp", "post_start_mean_gap_pp", "final_gap_pp", "final_loss_gap"):
                    a_vals = [float(adam_reps[(rep, st_idx)][gap_key]) for rep in matched_reps]
                    s_vals = [float(sgd_reps[(rep, st_idx)][gap_key]) for rep in matched_reps]
                    st_cmp[gap_key] = run_confirmatory_paired_analysis(a_vals, s_vals).to_serializable()
                adam_vs_sgd[f"H{st_idx}"] = st_cmp

    # Exploratory replicate-level associations between neuron diagnostics and plasticity gaps.
    associations: list[dict[str, Any]] = []
    diag_by_key = {
        (r["condition_group"], r["replicate"], r["stage_index"], r["eval_context"]): r
        for r in diag_rows
    }
    stage_by_key = {
        (r["condition_group"], r["replicate"], r["stage_index"]): r
        for r in stage_rows
    }
    neuron_features = (
        "dormant_le_0.01_pct",
        "mean_activation_rate",
        "fc1_norm_mean",
        "fc2_norm_mean",
        "pearson_mean_abs",
        "cosine_mean_abs",
        "activation_effective_rank",
    )
    for grp in groups:
        reps_g = sorted({r["replicate"] for r in stage_rows if r["condition_group"] == grp})
        if len(reps_g) < 3:
            continue
        for st_idx in M14_DEFAULT_PROBES:
            for ctx in ("current_task", "unseen_probe"):
                if not all((grp, rep, st_idx, ctx) in diag_by_key for rep in reps_g):
                    continue
                for target_metric in ("ep1_gap_pp", "final_gap_pp", "auc_gap_pp"):
                    y_vals = [float(stage_by_key[(grp, rep, st_idx)][target_metric]) for rep in reps_g]
                    for feat in neuron_features:
                        raw_x = [diag_by_key[(grp, rep, st_idx, ctx)][feat] for rep in reps_g]
                        if any(v is None for v in raw_x):
                            continue
                        x_vals = [float(v) for v in raw_x]
                        corr = compute_pearson_and_spearman(x_vals, y_vals)
                        associations.append(
                            {
                                "condition_group": grp,
                                "stage_index": st_idx,
                                "eval_context": ctx,
                                "neuron_feature": feat,
                                "plasticity_metric": target_metric,
                                **corr,
                            }
                        )

    csv_stage = _write_csv(bundle_dir / "replicate_stage_metrics.csv", stage_rows)
    csv_sub = _write_csv(bundle_dir / "sub_epoch_replicates.csv", sub_epoch_rows)
    csv_diag = _write_csv(bundle_dir / "neuron_stage_summary.csv", diag_rows)
    csv_rt = _write_csv(bundle_dir / "runtime_breakdown.csv", runtime_rows)
    csv_assoc = _write_csv(bundle_dir / "neuron_plasticity_associations.csv", associations)

    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    full_payload = {
        "experiment_id": bundle_dir.name,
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
            "device_info": get_device_info(),
        },
        "confirmatory_statistics": confirmatory_stats,
        "adam_vs_sgd_paired_by_replicate": adam_vs_sgd,
        "replicate_stage_rows": stage_rows,
        "neuron_diagnostic_rows": diag_rows,
        "neuron_plasticity_associations": associations,
        "runtime_rows": runtime_rows,
        "generated_csvs": {
            "replicate_stage_metrics_csv": str(csv_stage),
            "sub_epoch_replicates_csv": str(csv_sub),
            "neuron_stage_summary_csv": str(csv_diag),
            "runtime_breakdown_csv": str(csv_rt),
            "neuron_plasticity_associations_csv": str(csv_assoc),
        },
    }
    raw_out = bundle_dir / "raw_metrics.json"
    raw_out.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")
    stat_out = bundle_dir / "statistical_analysis.json"
    stat_out.write_text(
        json.dumps(
            {
                "experiment_id": bundle_dir.name,
                "primary_endpoint": "H9 Adam experienced minus fresh Epoch-1 probe accuracy gap (pp)",
                "confirmatory_statistics": confirmatory_stats,
                "adam_vs_sgd_paired_by_replicate": adam_vs_sgd,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return full_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone 14 confirmatory multi-seed plasticity & neuron study."
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["adam", "sgd", "analyze", "all"],
    )
    parser.add_argument("--num-replicates", type=int, default=5)
    parser.add_argument("--master-seed", type=int, default=M14_MASTER_SEED)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return parser.parse_args(argv)


def run_milestone_14(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.bundle_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bundle_dir = Path(args.results_dir) / f"milestone_14_{stamp}_confirmatory"
    else:
        bundle_dir = Path(args.bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    device = resolve_device(args.device)
    seed_plan = derive_replicate_seed_plan(
        num_replicates=args.num_replicates, master_seed=args.master_seed
    )

    print("=" * 94)
    print(f"MILESTONE 14: CONFIRMATORY VALIDATION & NEURON CORRELATES ({bundle_dir.name})")
    print("=" * 94)
    print(f"Git Commit : {git_info['commit_hash']} | clean={git_info['working_tree_clean']}")
    print(f"Device     : {device} | Phase={args.phase} | Replicates={args.num_replicates}")
    print(f"Bundle Dir : {bundle_dir}")
    print()

    if args.phase in ("adam", "all"):
        _execute_condition_replicates(
            condition_label="adam",
            optimizer_name="adam",
            learning_rate=0.001,
            seed_plan=seed_plan,
            bundle_dir=bundle_dir,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
            device_str=args.device,
        )

    if args.phase in ("sgd", "all"):
        _execute_condition_replicates(
            condition_label="sgd",
            optimizer_name="sgd",
            learning_rate=0.05,
            seed_plan=seed_plan,
            bundle_dir=bundle_dir,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
            device_str=args.device,
        )

    if args.phase in ("analyze", "all"):
        payload = run_confirmatory_analysis(bundle_dir)
        adam_stats = payload["confirmatory_statistics"].get("adam", {}).get("stages", {})
        sgd_stats = payload["confirmatory_statistics"].get("sgd", {}).get("stages", {})
        if "H9" in adam_stats:
            h9 = adam_stats["H9"]["ep1_gap_pp"]
            print(
                f"\n[Primary Endpoint] H9 Adam Ep1 gap: mean={h9['paired_diff']['mean']:+.2f} pp, "
                f"95% CI [{h9['paired_diff']['ci95_lower']:+.2f}, {h9['paired_diff']['ci95_upper']:+.2f}], "
                f"t={h9['paired_t_statistic']:.3f}, p={h9['paired_t_pvalue']:.4f}, "
                f"sign_flip_p={h9['sign_flip_test']['two_sided_pvalue']:.4f}"
            )
        if "H9" in sgd_stats:
            h9s = sgd_stats["H9"]["ep1_gap_pp"]
            print(
                f"[Control Endpoint] H9 SGD  Ep1 gap: mean={h9s['paired_diff']['mean']:+.2f} pp, "
                f"95% CI [{h9s['paired_diff']['ci95_lower']:+.2f}, {h9s['paired_diff']['ci95_upper']:+.2f}], "
                f"t={h9s['paired_t_statistic']:.3f}, p={h9s['paired_t_pvalue']:.4f}"
            )


if __name__ == "__main__":
    run_milestone_14()
