"""Milestone 15 experiment: controlled neuron-recycling intervention pilot.

Reuses the five verified Milestone 14 Adam (lr=0.001) H9 checkpoints on
10-task Permuted MNIST (BaselineMLP 784 -> 256 -> 10) and branches each
replicate into four paired experimental arms:

- Arm A (`baseline`): Untouched H9 checkpoint, fresh probe Adam(lr=0.001).
- Arm B (`random`): Uniform random selection of k=26 hidden neurons (~10%).
- Arm C (`dormancy`): Historical-train operational dormancy <= 1% (strictly
  no-relaxation: if eligible < 26, recycle only eligible neurons and record shortfall).
- Arm D (`similarity`): Historical-train top-5 off-diagonal |Pearson r| heuristic
  (k=26 highest-scored valid neurons; explicit NaN/constant policy).

Evaluates 5-epoch probe adaptation, Epoch-1 sub-epoch trajectories, and
pre-intervention / immediate post-intervention / post-probe 10-task retention.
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

from experiments.milestone_14 import (
    M14_EVAL_STEPS,
    ReplicateSeedSpec,
    derive_replicate_seed_plan,
)
from research.analysis.plasticity_metrics import (
    compare_probe_curves,
    compute_curve_metrics,
    evaluate_sub_epoch_probe,
    run_confirmatory_paired_analysis,
)
from research.datasets.mnist import DEFAULT_DATA_DIR, MNISTConfig, load_mnist
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    build_permuted_mnist_probe_task,
    create_permuted_mnist_tasks_from_datasets,
)
from research.datasets.tasks import TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    get_device_info,
    get_git_reproducibility_info,
    resolve_device,
    set_seed,
)
from research.training.baseline import (
    DEFAULT_CHECKPOINT_DIR,
    create_optimizer,
    evaluate_model,
    load_model_from_checkpoint,
)
from research.training.continual import DEFAULT_RESULTS_DIR
from research.training.neuron_recycling import (
    NeuronSelectionResult,
    collect_historical_selection_activations,
    reset_adam_optimizer_state_for_neurons,
    reset_hidden_neurons,
    select_dormant_neurons,
    select_random_neurons,
    select_similarity_neurons,
    sha256_file,
)
from research.training.plasticity_probe import (
    ProbeCurveResult,
    ProbeEpochPoint,
    train_probe_condition,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
M15_MASTER_SEED: int = 15_000
M15_RECYCLE_BUDGET: int = 26
M15_DORMANCY_THRESHOLD: float = 0.01
M15_SIMILARITY_TOP_K: int = 5
M15_SELECTION_SAMPLES_PER_TASK: int = 100
M15_PROBE_EPOCHS: int = 5
M15_BATCH_SIZE: int = 64
M15_TEST_BATCH_SIZE: int = 256
M15_LEARNING_RATE: float = 0.001
M15_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.97)
M15_ARM_NAMES: tuple[str, ...] = ("baseline", "random", "dormancy", "similarity")
M15_DEFAULT_M14_BUNDLE = (
    PROJECT_ROOT / "results" / "milestone_14_20261129_confirmatory"
)


@dataclass(frozen=True)
class M15ReplicatePlan:
    """Complete verified provenance and decoupled seeds for one M15 replicate."""

    replicate_index: int
    m14_experiment_id: str
    source_h9_checkpoint: str
    source_h9_sha256: str
    m14_summary_path: str
    m14_seed_spec: ReplicateSeedSpec
    selection_sampling_seed: int
    random_selection_seed: int
    param_reset_seed: int

    def to_serializable(self) -> dict[str, Any]:
        return {
            "replicate_index": int(self.replicate_index),
            "m14_experiment_id": self.m14_experiment_id,
            "source_h9_checkpoint": self.source_h9_checkpoint,
            "source_h9_sha256": self.source_h9_sha256,
            "m14_summary_path": self.m14_summary_path,
            "m14_seed_spec": self.m14_seed_spec.to_serializable(),
            "selection_sampling_seed": int(self.selection_sampling_seed),
            "random_selection_seed": int(self.random_selection_seed),
            "param_reset_seed": int(self.param_reset_seed),
        }


def derive_m15_seed_tuple(
    replicate_index: int,
    *,
    used_seeds: set[int] | None = None,
    master_seed: int = M15_MASTER_SEED,
) -> tuple[int, int, int, set[int]]:
    """Derive ``(selection_sampling_seed, random_selection_seed, param_reset_seed)`` deterministically."""
    used = set(used_seeds or ())
    m14_specs = derive_replicate_seed_plan(num_replicates=max(5, replicate_index))
    used.update({42, 43, 44, 10042, 20042})
    for sp in m14_specs:
        used.update(
            [
                sp.history_model_init_seed,
                sp.history_perm_seed,
                sp.history_data_order_seed,
                sp.probe_perm_seed,
                sp.probe_shuffle_seed,
                sp.fresh_init_seed,
            ]
        )

    def _draw(tag: int) -> int:
        salt = 0
        while True:
            rng = np.random.default_rng(
                np.random.SeedSequence([master_seed, replicate_index, tag, salt])
            )
            val = int(rng.integers(100_000, 999_999_999))
            if val not in used:
                used.add(val)
                return val
            salt += 1

    return _draw(1), _draw(2), _draw(3), used


def load_m14_cohort_plans(
    m14_bundle_dir: Path | str = M15_DEFAULT_M14_BUNDLE,
    *,
    num_replicates: int = 5,
    master_seed: int = M15_MASTER_SEED,
) -> tuple[tuple[M15ReplicatePlan, ...], dict[int, dict[str, Any]]]:
    """Load verified M14 Adam H9 provenance, fresh references, and M15 seeds."""
    bundle_path = Path(m14_bundle_dir)
    manifest_path = bundle_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"M14 manifest not found at {manifest_path}; cannot verify M14 H9 cohort."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replicates_map = manifest.get("replicates", {})

    m14_specs = derive_replicate_seed_plan(num_replicates=num_replicates)
    used_seeds: set[int] = set()
    plans: list[M15ReplicatePlan] = []
    m14_refs: dict[int, dict[str, Any]] = {}

    # Also read M14 sub-epoch fresh trajectories if present.
    sub_csv = bundle_path / "sub_epoch_replicates.csv"
    fresh_sub_by_rep: dict[int, list[dict[str, Any]]] = {r: [] for r in range(1, num_replicates + 1)}
    if sub_csv.exists():
        with sub_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["condition_group"] == "adam" and row["arm"] == "fresh":
                    rep_idx = int(row["replicate"])
                    if rep_idx in fresh_sub_by_rep:
                        fresh_sub_by_rep[rep_idx].append(
                            {
                                "step": int(row["step"]),
                                "samples_seen": int(row["samples_seen"]),
                                "test_accuracy": float(row["test_accuracy"]),
                                "test_loss": float(row["test_loss"]),
                            }
                        )

    for rep_idx in range(1, num_replicates + 1):
        key = f"adam_rep{rep_idx}"
        if key not in replicates_map:
            raise KeyError(f"Missing {key!r} in M14 manifest at {manifest_path}.")
        rep_entry = replicates_map[key]
        if rep_entry.get("status") != "completed":
            raise RuntimeError(f"M14 replicate {key} status is {rep_entry.get('status')!r}, not completed.")

        m14_res_dir = Path(rep_entry["results_dir"])
        summary_path = m14_res_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"M14 replicate summary missing at {summary_path}.")
        summary_json = json.loads(summary_path.read_text(encoding="utf-8"))

        h9_ckpt_str = summary_json["checkpoint_paths"][9]
        h9_ckpt_path = Path(h9_ckpt_str)
        if not h9_ckpt_path.exists():
            raise FileNotFoundError(f"M14 H9 checkpoint missing at {h9_ckpt_path}.")
        ckpt_sha = sha256_file(h9_ckpt_path)

        sel_seed, rand_seed, reset_seed, used_seeds = derive_m15_seed_tuple(
            rep_idx, used_seeds=used_seeds, master_seed=master_seed
        )
        plans.append(
            M15ReplicatePlan(
                replicate_index=rep_idx,
                m14_experiment_id=str(rep_entry["experiment_id"]),
                source_h9_checkpoint=str(h9_ckpt_path),
                source_h9_sha256=ckpt_sha,
                m14_summary_path=str(summary_path),
                m14_seed_spec=m14_specs[rep_idx - 1],
                selection_sampling_seed=sel_seed,
                random_selection_seed=rand_seed,
                param_reset_seed=reset_seed,
            )
        )

        h9_comp = [
            c for c in summary_json["plasticity_probe"]["stage_comparisons"]
            if int(c["stage_index"]) == 9
        ][0]
        m14_refs[rep_idx] = {
            "h9_experienced_curve": h9_comp["experienced"],
            "fresh_reference_curve": h9_comp["fresh_reference"],
            "fresh_sub_epoch": sorted(fresh_sub_by_rep.get(rep_idx, []), key=lambda x: x["step"]),
        }

    return tuple(plans), m14_refs


def _dicts_to_epoch_points(epoch_dicts: list[dict[str, Any]]) -> tuple[ProbeEpochPoint, ...]:
    return tuple(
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
    )


def evaluate_history_retention(
    model: BaselineMLP,
    history_sequence: TaskSequence,
    test_loaders: list[torch.utils.data.DataLoader[Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate ``model`` across all historical test sets without modifying weights."""
    criterion = torch.nn.CrossEntropyLoss()
    per_task: list[dict[str, Any]] = []
    total_eval_sec = 0.0
    for task, te_loader in zip(history_sequence, test_loaders):
        ev_loss, ev_acc, ev_sec, num_samples = evaluate_model(
            model, te_loader, criterion, device
        )
        total_eval_sec += float(ev_sec)
        per_task.append(
            {
                "task_index": int(task.task_index),
                "task_id": str(task.task_id),
                "test_loss": float(ev_loss),
                "test_accuracy": float(ev_acc),
                "eval_duration_sec": float(ev_sec),
                "num_samples": int(num_samples),
            }
        )
    accs = [row["test_accuracy"] for row in per_task]
    losses = [row["test_loss"] for row in per_task]
    return {
        "mean_accuracy": float(np.mean(accs)),
        "mean_loss": float(np.mean(losses)),
        "latest_task_accuracy": float(accs[-1]),
        "prior_tasks_mean_accuracy": float(np.mean(accs[:-1])) if len(accs) > 1 else None,
        "total_eval_sec": float(total_eval_sec),
        "per_task": per_task,
    }


def _save_branch_checkpoint(
    path: Path,
    *,
    model: BaselineMLP,
    plan: M15ReplicatePlan,
    arm_name: str,
    phase_tag: str,
    extra_metadata: dict[str, Any],
) -> str:
    """Save an independent branch checkpoint for an M15 intervention arm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.get_config(),
        "replicate_index": int(plan.replicate_index),
        "arm": arm_name,
        "phase_tag": phase_tag,
        "source_m14_experiment_id": plan.m14_experiment_id,
        "source_h9_checkpoint": plan.source_h9_checkpoint,
        "source_h9_sha256": plan.source_h9_sha256,
        "extra_metadata": extra_metadata,
    }
    torch.save(payload, path)
    return str(path)


def run_single_m15_replicate(
    plan: M15ReplicatePlan,
    m14_ref: dict[str, Any],
    *,
    mnist_bundle: Any,
    bundle_dir: Path,
    checkpoint_root: Path,
    device: torch.device,
    recycle_budget: int = M15_RECYCLE_BUDGET,
    dormancy_threshold: float = M15_DORMANCY_THRESHOLD,
    similarity_top_k: int = M15_SIMILARITY_TOP_K,
    samples_per_task: int = M15_SELECTION_SAMPLES_PER_TASK,
    probe_epochs: int = M15_PROBE_EPOCHS,
    batch_size: int = M15_BATCH_SIZE,
    test_batch_size: int = M15_TEST_BATCH_SIZE,
    learning_rate: float = M15_LEARNING_RATE,
    eval_steps: tuple[int, ...] = M14_EVAL_STEPS,
) -> dict[str, Any]:
    """Execute selection once and branch into all 4 paired arms for replicate ``plan``."""
    rep_idx = plan.replicate_index
    sp = plan.m14_seed_spec
    rep_start_wall = time.perf_counter()

    # 1. Verify source checkpoint immutability before starting.
    before_src_sha = sha256_file(plan.source_h9_checkpoint)
    if before_src_sha != plan.source_h9_sha256:
        raise RuntimeError(
            f"Source M14 checkpoint SHA mismatch before rep{rep_idx}: {before_src_sha} != {plan.source_h9_sha256}"
        )

    # 2. Rebuild exact M14 historical task sequence & unseen probe task (sharing loaded MNIST data).
    history_seq = create_permuted_mnist_tasks_from_datasets(
        train_dataset=mnist_bundle.train_dataset,
        test_dataset=mnist_bundle.test_dataset,
        config=PermutedMNISTConfig(
            num_tasks=10,
            seed=sp.history_perm_seed,
            normalize=True,
        ),
        dataset_metadata={"data_dir": str(mnist_bundle.train_dataset)},
    )
    history_hashes = {
        str(t.transform_info["permutation_sha256"])
        for t in history_seq
        if "permutation_sha256" in t.transform_info
    }
    probe_task = build_permuted_mnist_probe_task(
        history_seq,
        probe_seed=sp.probe_perm_seed,
        task_id=f"permuted_mnist_probe_rep{rep_idx}",
    )
    probe_hash = str(probe_task.transform_info["permutation_sha256"])
    if probe_hash in history_hashes:
        raise RuntimeError(f"Probe permutation collided with history tasks on rep{rep_idx}!")

    # Deterministic history test loaders for retention evaluation (Tasks 0..9 test splits).
    history_test_loaders = [
        task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=False,
            shuffle_test=False,
            seed=plan.selection_sampling_seed,
        )[1]
        for task in history_seq
    ]

    # 3. Load untouched H9 checkpoint and collect historical-training-only selection activations ONCE.
    h9_model, _ = load_model_from_checkpoint(plan.source_h9_checkpoint, device=device)

    pre_ret_start = time.perf_counter()
    pre_retention = evaluate_history_retention(
        h9_model, history_seq, history_test_loaders, device
    )
    pre_retention_wall = time.perf_counter() - pre_ret_start

    sel_data = collect_historical_selection_activations(
        h9_model,
        history_seq,
        samples_per_task=samples_per_task,
        sampling_seed=plan.selection_sampling_seed,
        batch_size=test_batch_size,
        device=device,
    )
    sel_dir = bundle_dir / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    sel_npz = sel_dir / f"rep{rep_idx}_historical_selection_activations.npz"
    np.savez_compressed(
        sel_npz,
        activations=sel_data.activations.astype(np.float32),
    )

    # Also compute Task-9-only dormancy count strictly for descriptive limitation context (not used for Arm C).
    task9_acts = sel_data.activations[-samples_per_task:, :]
    task9_dorm_le_001 = int(np.sum(np.mean(task9_acts > 0.0, axis=0) <= dormancy_threshold))

    # Run selection algorithms BEFORE touching any probe data or probe training.
    sel_random = select_random_neurons(
        hidden_dim=h9_model.hidden_dim,
        budget=recycle_budget,
        seed=plan.random_selection_seed,
    )
    sel_dormancy = select_dormant_neurons(
        sel_data.activations,
        budget=recycle_budget,
        dormancy_threshold=dormancy_threshold,
    )
    sel_similarity = select_similarity_neurons(
        sel_data.activations,
        budget=recycle_budget,
        top_k=similarity_top_k,
    )

    selections: dict[str, NeuronSelectionResult] = {
        "baseline": NeuronSelectionResult(
            algorithm="baseline",
            hidden_dim=h9_model.hidden_dim,
            requested_budget=0,
            eligible_count=0,
            selected_count=0,
            budget_shortfall=0,
            fraction_recycled=0.0,
            selected_indices=(),
            per_neuron_scores=tuple(0.0 for _ in range(h9_model.hidden_dim)),
            per_neuron_activation_rates=None,
            score_definition="no_recycling_baseline",
            undefined_policy="not_applicable",
            undefined_neuron_count=0,
            undefined_pair_count=0,
            selection_time_sec=0.0,
            selection_seed=None,
        ),
        "random": sel_random,
        "dormancy": sel_dormancy,
        "similarity": sel_similarity,
    }

    del h9_model

    # 4. Branch into all 4 paired arms from fresh reads of the untouched H9 checkpoint.
    arm_results: dict[str, Any] = {}
    sub_epoch_rows: list[dict[str, Any]] = []

    fresh_curve_pts = _dicts_to_epoch_points(m14_ref["fresh_reference_curve"]["epochs"])
    fresh_norm = compute_curve_metrics(fresh_curve_pts, condition="fresh_reference", thresholds=M15_THRESHOLDS)
    fresh_curve_obj = ProbeCurveResult(
        condition="fresh_reference",
        init_seed=sp.fresh_init_seed,
        epochs=fresh_curve_pts,
        initial_test_accuracy=fresh_norm.initial_accuracy,
        initial_test_loss=fresh_norm.initial_loss,
        final_test_accuracy=fresh_norm.final_accuracy,
        final_test_loss=fresh_norm.final_loss,
        initial_train_accuracy=fresh_curve_pts[0].train_accuracy,
        initial_train_loss=fresh_curve_pts[0].train_loss,
        final_train_accuracy=fresh_curve_pts[-1].train_accuracy,
        final_train_loss=fresh_curve_pts[-1].train_loss,
        learning_gain=fresh_norm.learning_gain_acc,
        epochs_to_threshold=dict(fresh_norm.epochs_to_thresholds),
        total_train_time_sec=float(m14_ref["fresh_reference_curve"]["total_train_time_sec"]),
        total_eval_time_sec=float(m14_ref["fresh_reference_curve"]["total_eval_time_sec"]),
    )

    rep_ckpt_dir = checkpoint_root / f"rep{rep_idx}"

    for arm_name in M15_ARM_NAMES:
        arm_start = time.perf_counter()
        sel_res = selections[arm_name]

        # Fresh read from untouched H9 source checkpoint.
        arm_model, _ = load_model_from_checkpoint(plan.source_h9_checkpoint, device=device)

        # Apply intervention (if arm != baseline).
        set_seed(seed=sp.probe_shuffle_seed, deterministic=True, device=device)
        probe_optimizer = create_optimizer(
            arm_model,
            optimizer_name="adam",
            learning_rate=learning_rate,
        )

        if arm_name == "baseline":
            param_audit = reset_hidden_neurons(arm_model, (), seed=plan.param_reset_seed)
            opt_audit = reset_adam_optimizer_state_for_neurons(probe_optimizer, arm_model, ())
        else:
            param_audit = reset_hidden_neurons(
                arm_model, sel_res.selected_indices, seed=plan.param_reset_seed
            )
            opt_audit = reset_adam_optimizer_state_for_neurons(
                probe_optimizer, arm_model, sel_res.selected_indices
            )

        pre_probe_ckpt = _save_branch_checkpoint(
            rep_ckpt_dir / f"{arm_name}_pre_probe.pt",
            model=arm_model,
            plan=plan,
            arm_name=arm_name,
            phase_tag="post_intervention_pre_probe",
            extra_metadata={
                "selection": sel_res.to_serializable(),
                "param_audit": param_audit.to_serializable(),
                "opt_audit": opt_audit.to_serializable(),
            },
        )

        # Immediate post-intervention retention before probe training.
        if sel_res.selected_count == 0:
            immed_retention = pre_retention
            immed_ret_sec = 0.0
        else:
            immed_t0 = time.perf_counter()
            immed_retention = evaluate_history_retention(
                arm_model, history_seq, history_test_loaders, device
            )
            immed_ret_sec = time.perf_counter() - immed_t0

        # Train 5 epochs on unseen probe task (matched shuffle & fresh Adam optimizer).
        # Note: train_probe_condition creates its own fresh Adam optimizer internally on probe arm,
        # which is identical at step 0 (`optimizer.state == {}`) after parameter reset!
        probe_train_loader, probe_test_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=sp.probe_shuffle_seed,
        )
        del probe_optimizer
        probe_start = time.perf_counter()
        set_seed(seed=sp.probe_shuffle_seed, deterministic=True, device=device)
        probe_curve = train_probe_condition(
            arm_model,
            probe_train_loader,
            probe_test_loader,
            condition=f"arm_{arm_name}",
            init_seed=None,
            learning_rate=learning_rate,
            probe_epochs=probe_epochs,
            accuracy_thresholds=M15_THRESHOLDS,
            device=device,
            optimizer_name="adam",
        )
        probe_wall_sec = time.perf_counter() - probe_start

        post_probe_ckpt = _save_branch_checkpoint(
            rep_ckpt_dir / f"{arm_name}_post_probe.pt",
            model=arm_model,
            plan=plan,
            arm_name=arm_name,
            phase_tag="post_probe",
            extra_metadata={"final_probe_accuracy": probe_curve.final_test_accuracy},
        )

        # Post-probe retention across all 10 historical tasks.
        post_ret_start = time.perf_counter()
        post_retention = evaluate_history_retention(
            arm_model, history_seq, history_test_loaders, device
        )
        post_ret_sec = time.perf_counter() - post_ret_start

        # Sub-epoch Epoch-1 probe trajectory from saved pre_probe branch checkpoint.
        sub_model, _ = load_model_from_checkpoint(pre_probe_ckpt, device=device)
        sub_tr_loader, sub_te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=sp.probe_shuffle_seed,
        )
        set_seed(seed=sp.probe_shuffle_seed, deterministic=True, device=device)
        sub_pts, sub_sec = evaluate_sub_epoch_probe(
            sub_model,
            sub_tr_loader,
            sub_te_loader,
            learning_rate=learning_rate,
            optimizer_name="adam",
            eval_steps=eval_steps,
            device=device,
        )
        for pt in sub_pts:
            sub_epoch_rows.append(
                {
                    "replicate": rep_idx,
                    "arm": arm_name,
                    "step": int(pt.step),
                    "samples_seen": int(pt.samples_seen),
                    "test_accuracy": float(pt.test_accuracy),
                    "test_loss": float(pt.test_loss),
                }
            )

        curve_metrics = compute_curve_metrics(
            probe_curve.epochs, condition=arm_name, thresholds=M15_THRESHOLDS
        )
        vs_fresh = compare_probe_curves(
            probe_curve.epochs,
            fresh_curve_obj.epochs,
            thresholds=M15_THRESHOLDS,
        )

        arm_wall_sec = time.perf_counter() - arm_start
        arm_results[arm_name] = {
            "arm": arm_name,
            "selection": sel_res.to_serializable(),
            "param_audit": param_audit.to_serializable(),
            "opt_audit": opt_audit.to_serializable(),
            "pre_probe_checkpoint": pre_probe_ckpt,
            "post_probe_checkpoint": post_probe_ckpt,
            "probe_curve": probe_curve.to_serializable(),
            "curve_metrics": curve_metrics.to_serializable(),
            "vs_m14_fresh_reference": vs_fresh.to_serializable(),
            "sub_epoch_points": [pt.to_serializable() for pt in sub_pts],
            "retention": {
                "immediate_post_intervention": immed_retention,
                "post_probe": post_retention,
                "immediate_mean_delta_pp": 100.0
                * (immed_retention["mean_accuracy"] - pre_retention["mean_accuracy"]),
                "post_probe_mean_delta_pp": 100.0
                * (post_retention["mean_accuracy"] - pre_retention["mean_accuracy"]),
                "immediate_latest_task_delta_pp": 100.0
                * (
                    immed_retention["latest_task_accuracy"]
                    - pre_retention["latest_task_accuracy"]
                ),
                "post_probe_latest_task_delta_pp": 100.0
                * (
                    post_retention["latest_task_accuracy"]
                    - pre_retention["latest_task_accuracy"]
                ),
            },
            "runtime_sec": {
                "selection_stat_collection_sec": float(
                    sel_data.collection_time_sec if arm_name in ("dormancy", "similarity") else 0.0
                ),
                "selection_scoring_sec": float(sel_res.selection_time_sec),
                "param_reset_sec": float(param_audit.reset_time_sec),
                "opt_state_reset_sec": float(opt_audit.reset_time_sec),
                "immediate_retention_eval_sec": float(immed_ret_sec),
                "probe_training_sec": float(probe_wall_sec),
                "post_probe_retention_eval_sec": float(post_ret_sec),
                "sub_epoch_eval_sec": float(sub_sec),
                "arm_total_sec": float(arm_wall_sec),
            },
        }

    # Include M14 fresh sub-epoch rows for context in sub_epoch_curves.csv.
    for row in m14_ref["fresh_sub_epoch"]:
        sub_epoch_rows.append(
            {
                "replicate": rep_idx,
                "arm": "m14_fresh_reference",
                "step": int(row["step"]),
                "samples_seen": int(row["samples_seen"]),
                "test_accuracy": float(row["test_accuracy"]),
                "test_loss": float(row["test_loss"]),
            }
        )

    # Pair every intervention arm against Arm A (`baseline`) within this replicate.
    baseline_pts = _dicts_to_epoch_points(arm_results["baseline"]["probe_curve"]["epochs"])
    baseline_post_ret = arm_results["baseline"]["retention"]["post_probe"]["mean_accuracy"]
    for arm_name in M15_ARM_NAMES:
        arm_pts = _dicts_to_epoch_points(arm_results[arm_name]["probe_curve"]["epochs"])
        vs_base = compare_probe_curves(
            arm_pts,
            baseline_pts,
            thresholds=M15_THRESHOLDS,
        )
        arm_results[arm_name]["vs_baseline"] = vs_base.to_serializable()
        arm_results[arm_name]["retention"]["post_probe_vs_baseline_delta_pp"] = 100.0 * (
            arm_results[arm_name]["retention"]["post_probe"]["mean_accuracy"]
            - baseline_post_ret
        )

    # Verify source M14 checkpoint remained untouched at end of replicate.
    after_src_sha = sha256_file(plan.source_h9_checkpoint)
    if after_src_sha != plan.source_h9_sha256:
        raise RuntimeError(
            f"Source M14 checkpoint was modified during rep{rep_idx}: {after_src_sha} != {plan.source_h9_sha256}"
        )

    rep_total_sec = time.perf_counter() - rep_start_wall
    return {
        "replicate_index": rep_idx,
        "status": "completed",
        "plan": plan.to_serializable(),
        "source_checkpoint_verified_unchanged": True,
        "selection_data_provenance": sel_data.to_provenance_dict(),
        "selection_activation_npz": str(sel_npz),
        "task9_only_dormant_le_0.01_count_diagnostic": task9_dorm_le_001,
        "pre_intervention_retention": pre_retention,
        "pre_intervention_retention_eval_sec": float(pre_retention_wall),
        "m14_h9_experienced_final_acc": float(m14_ref["h9_experienced_curve"]["final_test_accuracy"]),
        "m14_fresh_reference": m14_ref["fresh_reference_curve"],
        "arms": arm_results,
        "sub_epoch_rows": sub_epoch_rows,
        "replicate_total_sec": float(rep_total_sec),
    }


def compute_m15_statistical_analysis(
    replicate_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired statistical analyses across the independent history replicates."""
    completed = sorted(
        [r for r in replicate_outcomes if r.get("status") == "completed"],
        key=lambda r: int(r["replicate_index"]),
    )
    if len(completed) < 2:
        return {"n": len(completed), "error": "Need at least 2 completed replicates."}

    contrasts: list[tuple[str, str, str, str]] = [
        ("similarity_vs_baseline", "similarity", "baseline", "PRIMARY"),
        ("random_vs_baseline", "random", "baseline", "SECONDARY"),
        ("dormancy_vs_baseline", "dormancy", "baseline", "SECONDARY"),
        ("similarity_vs_random", "similarity", "random", "SECONDARY"),
        ("dormancy_vs_random", "dormancy", "random", "SECONDARY"),
        ("similarity_vs_dormancy", "similarity", "dormancy", "SECONDARY"),
    ]

    def _extract(arm: str, metric_key: str) -> list[float]:
        out: list[float] = []
        for rep in completed:
            a = rep["arms"][arm]
            cm = a["curve_metrics"]
            pts = a["probe_curve"]["epochs"]
            ret = a["retention"]
            if metric_key == "final_accuracy_pp":
                out.append(100.0 * float(cm["final_accuracy"]))
            elif metric_key == "ep1_accuracy_pp":
                out.append(100.0 * float(pts[1]["test_accuracy"]))
            elif metric_key == "initial_accuracy_pp":
                out.append(100.0 * float(cm["initial_accuracy"]))
            elif metric_key == "post_start_mean_accuracy_pp":
                out.append(100.0 * float(cm["post_start_mean_accuracy"]))
            elif metric_key == "auc_accuracy_pp":
                out.append(100.0 * float(cm["auc_accuracy"]))
            elif metric_key == "learning_gain_pp":
                out.append(100.0 * float(cm["learning_gain_acc"]))
            elif metric_key == "final_loss":
                out.append(float(cm["final_loss"]))
            elif metric_key == "post_probe_retention_mean_pp":
                out.append(100.0 * float(ret["post_probe"]["mean_accuracy"]))
            elif metric_key == "immed_retention_delta_pp":
                out.append(float(ret["immediate_mean_delta_pp"]))
            elif metric_key == "post_probe_retention_delta_pp":
                out.append(float(ret["post_probe_mean_delta_pp"]))
            elif metric_key == "sub_step25_acc_pp":
                step25 = [p for p in a["sub_epoch_points"] if int(p["step"]) == 25][0]
                out.append(100.0 * float(step25["test_accuracy"]))
            else:
                raise KeyError(f"Unknown metric_key {metric_key!r}")
        return out

    metric_specs = [
        "final_accuracy_pp",
        "ep1_accuracy_pp",
        "sub_step25_acc_pp",
        "initial_accuracy_pp",
        "post_start_mean_accuracy_pp",
        "auc_accuracy_pp",
        "learning_gain_pp",
        "final_loss",
        "post_probe_retention_mean_pp",
        "immed_retention_delta_pp",
        "post_probe_retention_delta_pp",
    ]

    paired_analyses: dict[str, Any] = {}
    for contrast_name, arm_left, arm_right, hierarchy in contrasts:
        metrics_block: dict[str, Any] = {}
        for idx, m_key in enumerate(metric_specs):
            left_vals = _extract(arm_left, m_key)
            right_vals = _extract(arm_right, m_key)
            res = run_confirmatory_paired_analysis(
                left_vals,
                right_vals,
                bootstrap_seed=15900 + idx,
            ).to_serializable()
            metrics_block[m_key] = res
        paired_analyses[contrast_name] = {
            "hierarchy": hierarchy,
            "left_arm": arm_left,
            "right_arm": arm_right,
            "metrics": metrics_block,
        }

    # Also compute each arm vs M14 fresh_reference.
    vs_fresh_analyses: dict[str, Any] = {}
    for arm_name in M15_ARM_NAMES:
        arm_blocks: dict[str, Any] = {}
        for m_key, getter in (
            ("final_accuracy_pp", lambda r: 100.0 * float(r["m14_fresh_reference"]["final_test_accuracy"])),
            ("ep1_accuracy_pp", lambda r: 100.0 * float(r["m14_fresh_reference"]["epochs"][1]["test_accuracy"])),
            ("post_start_mean_accuracy_pp", lambda r: 100.0 * float(np.mean([e["test_accuracy"] for e in r["m14_fresh_reference"]["epochs"][1:]]))),
            ("final_loss", lambda r: float(r["m14_fresh_reference"]["final_test_loss"])),
        ):
            left_vals = _extract(arm_name, m_key)
            fresh_vals = [getter(rep) for rep in completed]
            arm_blocks[m_key] = run_confirmatory_paired_analysis(
                left_vals,
                fresh_vals,
                bootstrap_seed=15950,
            ).to_serializable()
        vs_fresh_analyses[arm_name] = arm_blocks

    # Arm-wise descriptive summaries (including retention & runtime).
    arm_summaries: dict[str, Any] = {}
    for arm_name in M15_ARM_NAMES:
        arm_summaries[arm_name] = {
            m_key: {
                "values": _extract(arm_name, m_key),
                "mean": float(np.mean(_extract(arm_name, m_key))),
                "std": float(np.std(_extract(arm_name, m_key), ddof=1)),
                "median": float(np.median(_extract(arm_name, m_key))),
            }
            for m_key in metric_specs
        }

    return {
        "n_replicates": len(completed),
        "primary_endpoint": {
            "name": "similarity_final_probe_accuracy_minus_baseline_final_probe_accuracy_pp",
            "analysis": paired_analyses["similarity_vs_baseline"]["metrics"]["final_accuracy_pp"],
        },
        "paired_contrasts": paired_analyses,
        "vs_m14_fresh_reference": vs_fresh_analyses,
        "arm_summaries": arm_summaries,
    }


def write_m15_bundle(
    *,
    bundle_dir: Path,
    experiment_id: str,
    git_info: Any,
    device_str: str,
    replicate_outcomes: list[dict[str, Any]],
    failed_runs: list[dict[str, Any]],
    stats: dict[str, Any],
) -> dict[str, str]:
    """Write structured CSVs and JSON bundle artifacts strictly from raw results."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    completed = sorted(
        [r for r in replicate_outcomes if r.get("status") == "completed"],
        key=lambda r: int(r["replicate_index"]),
    )

    csv_paths: dict[str, str] = {}

    # 1. replicate_arm_metrics.csv
    arm_csv = bundle_dir / "replicate_arm_metrics.csv"
    with arm_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicate",
                "m14_experiment_id",
                "arm",
                "requested_budget",
                "eligible_count",
                "selected_count",
                "budget_shortfall",
                "fraction_recycled",
                "modified_params",
                "init_acc_pp",
                "ep1_acc_pp",
                "ep2_acc_pp",
                "ep3_acc_pp",
                "ep4_acc_pp",
                "ep5_final_acc_pp",
                "post_start_mean_acc_pp",
                "auc_acc_pp",
                "learning_gain_pp",
                "final_loss",
                "ep_to_0.95",
                "ep_to_0.97",
                "vs_baseline_ep1_gap_pp",
                "vs_baseline_final_gap_pp",
                "vs_baseline_post_start_gap_pp",
                "vs_baseline_auc_gap_pp",
                "vs_baseline_final_loss_gap",
                "m14_fresh_final_acc_pp",
                "vs_m14_fresh_final_gap_pp",
                "vs_m14_fresh_ep1_gap_pp",
                "pre_retention_mean_pp",
                "immed_retention_mean_pp",
                "immed_retention_delta_pp",
                "post_probe_retention_mean_pp",
                "post_probe_retention_delta_pp",
                "post_probe_retention_vs_baseline_pp",
            ],
        )
        writer.writeheader()
        for rep in completed:
            pre_mean = 100.0 * float(rep["pre_intervention_retention"]["mean_accuracy"])
            for arm_name in M15_ARM_NAMES:
                a = rep["arms"][arm_name]
                sel = a["selection"]
                cm = a["curve_metrics"]
                pts = a["probe_curve"]["epochs"]
                vb = a["vs_baseline"]
                vf = a["vs_m14_fresh_reference"]
                ret = a["retention"]
                thr = cm["epochs_to_thresholds"]
                writer.writerow(
                    {
                        "replicate": rep["replicate_index"],
                        "m14_experiment_id": rep["plan"]["m14_experiment_id"],
                        "arm": arm_name,
                        "requested_budget": sel["requested_budget"],
                        "eligible_count": sel["eligible_count"],
                        "selected_count": sel["selected_count"],
                        "budget_shortfall": sel["budget_shortfall"],
                        "fraction_recycled": f"{sel['fraction_recycled']:.6f}",
                        "modified_params": a["param_audit"]["total_modified_parameters"],
                        "init_acc_pp": f"{100.0 * cm['initial_accuracy']:.4f}",
                        "ep1_acc_pp": "" if len(pts) <= 1 else f"{100.0 * pts[1]['test_accuracy']:.4f}",
                        "ep2_acc_pp": "" if len(pts) <= 2 else f"{100.0 * pts[2]['test_accuracy']:.4f}",
                        "ep3_acc_pp": "" if len(pts) <= 3 else f"{100.0 * pts[3]['test_accuracy']:.4f}",
                        "ep4_acc_pp": "" if len(pts) <= 4 else f"{100.0 * pts[4]['test_accuracy']:.4f}",
                        "ep5_final_acc_pp": f"{100.0 * cm['final_accuracy']:.4f}",
                        "post_start_mean_acc_pp": f"{100.0 * cm['post_start_mean_accuracy']:.4f}",
                        "auc_acc_pp": f"{100.0 * cm['auc_accuracy']:.4f}",
                        "learning_gain_pp": f"{100.0 * cm['learning_gain_acc']:.4f}",
                        "final_loss": f"{cm['final_loss']:.6f}",
                        "ep_to_0.95": "not_reached" if thr.get("0.95") is None else str(thr["0.95"]),
                        "ep_to_0.97": "not_reached" if thr.get("0.97") is None else str(thr["0.97"]),
                        "vs_baseline_ep1_gap_pp": f"{vb['epoch_1_accuracy_gap_pp']:.4f}",
                        "vs_baseline_final_gap_pp": f"{vb['final_accuracy_gap_pp']:.4f}",
                        "vs_baseline_post_start_gap_pp": f"{vb['post_start_mean_accuracy_gap_pp']:.4f}",
                        "vs_baseline_auc_gap_pp": f"{vb['auc_accuracy_gap_pp']:.4f}",
                        "vs_baseline_final_loss_gap": f"{vb['final_loss_gap']:.6f}",
                        "m14_fresh_final_acc_pp": f"{100.0 * float(rep['m14_fresh_reference']['final_test_accuracy']):.4f}",
                        "vs_m14_fresh_final_gap_pp": f"{vf['final_accuracy_gap_pp']:.4f}",
                        "vs_m14_fresh_ep1_gap_pp": f"{vf['epoch_1_accuracy_gap_pp']:.4f}",
                        "pre_retention_mean_pp": f"{pre_mean:.4f}",
                        "immed_retention_mean_pp": f"{100.0 * ret['immediate_post_intervention']['mean_accuracy']:.4f}",
                        "immed_retention_delta_pp": f"{ret['immediate_mean_delta_pp']:.4f}",
                        "post_probe_retention_mean_pp": f"{100.0 * ret['post_probe']['mean_accuracy']:.4f}",
                        "post_probe_retention_delta_pp": f"{ret['post_probe_mean_delta_pp']:.4f}",
                        "post_probe_retention_vs_baseline_pp": f"{ret['post_probe_vs_baseline_delta_pp']:.4f}",
                    }
                )
    csv_paths["replicate_arm_metrics"] = str(arm_csv)

    # 2. learning_curves.csv
    lc_csv = bundle_dir / "learning_curves.csv"
    with lc_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["replicate", "arm", "epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy"],
        )
        writer.writeheader()
        for rep in completed:
            for arm_name in M15_ARM_NAMES:
                for pt in rep["arms"][arm_name]["probe_curve"]["epochs"]:
                    writer.writerow(
                        {
                            "replicate": rep["replicate_index"],
                            "arm": arm_name,
                            "epoch": pt["epoch"],
                            "train_loss": f"{pt['train_loss']:.8f}",
                            "train_accuracy": f"{pt['train_accuracy']:.8f}",
                            "test_loss": f"{pt['test_loss']:.8f}",
                            "test_accuracy": f"{pt['test_accuracy']:.8f}",
                        }
                    )
            for pt in rep["m14_fresh_reference"]["epochs"]:
                writer.writerow(
                    {
                        "replicate": rep["replicate_index"],
                        "arm": "m14_fresh_reference",
                        "epoch": pt["epoch"],
                        "train_loss": f"{pt['train_loss']:.8f}",
                        "train_accuracy": f"{pt['train_accuracy']:.8f}",
                        "test_loss": f"{pt['test_loss']:.8f}",
                        "test_accuracy": f"{pt['test_accuracy']:.8f}",
                    }
                )
    csv_paths["learning_curves"] = str(lc_csv)

    # 3. sub_epoch_curves.csv
    sub_csv = bundle_dir / "sub_epoch_curves.csv"
    with sub_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["replicate", "arm", "step", "samples_seen", "test_accuracy", "test_loss"],
        )
        writer.writeheader()
        for rep in completed:
            for row in rep["sub_epoch_rows"]:
                writer.writerow(row)
    csv_paths["sub_epoch_curves"] = str(sub_csv)

    # 4. taskwise_retention.csv
    tw_csv = bundle_dir / "taskwise_retention.csv"
    with tw_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["replicate", "arm", "eval_phase", "task_index", "task_id", "test_accuracy", "test_loss"],
        )
        writer.writeheader()
        for rep in completed:
            for row in rep["pre_intervention_retention"]["per_task"]:
                writer.writerow(
                    {
                        "replicate": rep["replicate_index"],
                        "arm": "pre_intervention_h9",
                        "eval_phase": "pre_intervention",
                        "task_index": row["task_index"],
                        "task_id": row["task_id"],
                        "test_accuracy": f"{row['test_accuracy']:.6f}",
                        "test_loss": f"{row['test_loss']:.6f}",
                    }
                )
            for arm_name in M15_ARM_NAMES:
                for phase_key in ("immediate_post_intervention", "post_probe"):
                    for row in rep["arms"][arm_name]["retention"][phase_key]["per_task"]:
                        writer.writerow(
                            {
                                "replicate": rep["replicate_index"],
                                "arm": arm_name,
                                "eval_phase": phase_key,
                                "task_index": row["task_index"],
                                "task_id": row["task_id"],
                                "test_accuracy": f"{row['test_accuracy']:.6f}",
                                "test_loss": f"{row['test_loss']:.6f}",
                            }
                        )
    csv_paths["taskwise_retention"] = str(tw_csv)

    # 5. selection_summary.csv
    sel_csv = bundle_dir / "selection_summary.csv"
    with sel_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicate",
                "arm",
                "algorithm",
                "requested_budget",
                "eligible_count",
                "selected_count",
                "budget_shortfall",
                "task9_only_dormant_le_0.01_diagnostic",
                "undefined_neuron_count",
                "undefined_pair_count",
                "selected_indices",
                "selected_scores",
            ],
        )
        writer.writeheader()
        for rep in completed:
            for arm_name in M15_ARM_NAMES:
                sel = rep["arms"][arm_name]["selection"]
                indices = sel["selected_indices"]
                per_scores = sel["per_neuron_scores"]
                sel_scores = [per_scores[i] for i in indices]
                writer.writerow(
                    {
                        "replicate": rep["replicate_index"],
                        "arm": arm_name,
                        "algorithm": sel["algorithm"],
                        "requested_budget": sel["requested_budget"],
                        "eligible_count": sel["eligible_count"],
                        "selected_count": sel["selected_count"],
                        "budget_shortfall": sel["budget_shortfall"],
                        "task9_only_dormant_le_0.01_diagnostic": rep["task9_only_dormant_le_0.01_count_diagnostic"],
                        "undefined_neuron_count": sel["undefined_neuron_count"],
                        "undefined_pair_count": sel["undefined_pair_count"],
                        "selected_indices": json.dumps(indices),
                        "selected_scores": json.dumps([None if s is None else round(float(s), 6) for s in sel_scores]),
                    }
                )
    csv_paths["selection_summary"] = str(sel_csv)

    # 6. runtime_breakdown.csv
    rt_csv = bundle_dir / "runtime_breakdown.csv"
    with rt_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicate",
                "arm",
                "selection_stat_collection_sec",
                "selection_scoring_sec",
                "param_reset_sec",
                "opt_state_reset_sec",
                "immediate_retention_eval_sec",
                "probe_training_sec",
                "post_probe_retention_eval_sec",
                "sub_epoch_eval_sec",
                "arm_total_sec",
            ],
        )
        writer.writeheader()
        for rep in completed:
            for arm_name in M15_ARM_NAMES:
                rt = rep["arms"][arm_name]["runtime_sec"]
                writer.writerow({"replicate": rep["replicate_index"], "arm": arm_name, **rt})
    csv_paths["runtime_breakdown"] = str(rt_csv)

    git_payload = git_info.to_serializable() if hasattr(git_info, "to_serializable") else dict(git_info)
    # 7. JSON outputs
    raw_path = bundle_dir / "raw_metrics.json"
    raw_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_reproducibility": git_payload,
                "environment": {
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                    "numpy_version": np.__version__,
                    "device": device_str,
                    "device_info": get_device_info(),
                },
                "replicates": replicate_outcomes,
                "failed_runs": failed_runs,
                "generated_csvs": csv_paths,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    stats_path = bundle_dir / "statistical_analysis.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "status": "completed" if not failed_runs else "completed_with_failures",
                "num_completed_replicates": len(completed),
                "num_failed_runs": len(failed_runs),
                "failed_runs": failed_runs,
                "git_reproducibility": git_payload,
                "csv_paths": csv_paths,
                "raw_metrics_path": str(raw_path),
                "statistical_analysis_path": str(stats_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        **csv_paths,
        "raw_metrics": str(raw_path),
        "statistical_analysis": str(stats_path),
        "manifest": str(manifest_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 15 neuron-recycling pilot.")
    parser.add_argument(
        "--m14-bundle-dir",
        type=Path,
        default=M15_DEFAULT_M14_BUNDLE,
        help="Path to M14 confirmatory bundle containing manifest.json.",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Output bundle directory (defaults to timestamped dir under results/).",
    )
    parser.add_argument(
        "--num-replicates",
        type=int,
        default=5,
        help="Number of independent M14 H9 replicates to branch (default: 5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device ('auto', 'mps', 'cuda', 'cpu').",
    )
    args = parser.parse_args(argv)

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"milestone_15_{ts_tag}_intervention"
    bundle_dir = (
        Path(args.bundle_dir)
        if args.bundle_dir is not None
        else Path(DEFAULT_RESULTS_DIR) / experiment_id
    )
    checkpoint_root = Path(DEFAULT_CHECKPOINT_DIR) / experiment_id

    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    device = resolve_device(args.device)
    plans, m14_refs = load_m14_cohort_plans(
        args.m14_bundle_dir, num_replicates=args.num_replicates
    )
    mnist_bundle = load_mnist(
        MNISTConfig(data_dir=DEFAULT_DATA_DIR, download=False, normalize=True, seed=42)
    )

    git_hash = str(git_info.get("commit_hash") or "unknown")[:12]
    git_clean = git_info.get("working_tree_clean")
    print(
        f"[M15] Starting {experiment_id} | git={git_hash} clean={git_clean} | device={device}",
        flush=True,
    )

    replicate_outcomes: list[dict[str, Any]] = []
    failed_runs: list[dict[str, Any]] = []

    for plan in plans:
        r_idx = plan.replicate_index
        print(
            f"[M15] Running replicate {r_idx}/{len(plans)} from {plan.m14_experiment_id} ...",
            flush=True,
        )
        try:
            outcome = run_single_m15_replicate(
                plan,
                m14_refs[r_idx],
                mnist_bundle=mnist_bundle,
                bundle_dir=bundle_dir,
                checkpoint_root=checkpoint_root,
                device=device,
            )
            replicate_outcomes.append(outcome)
            base_acc = 100.0 * outcome["arms"]["baseline"]["probe_curve"]["final_test_accuracy"]
            sim_acc = 100.0 * outcome["arms"]["similarity"]["probe_curve"]["final_test_accuracy"]
            rnd_acc = 100.0 * outcome["arms"]["random"]["probe_curve"]["final_test_accuracy"]
            dor_acc = 100.0 * outcome["arms"]["dormancy"]["probe_curve"]["final_test_accuracy"]
            print(
                f"[M15] Rep {r_idx} done ({outcome['replicate_total_sec']:.1f}s) | "
                f"Ep5 Acc: base={base_acc:.2f}% rnd={rnd_acc:.2f}% dor={dor_acc:.2f}% sim={sim_acc:.2f}% "
                f"| sim-base={sim_acc - base_acc:+.2f} pp",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "replicate_index": r_idx,
                "m14_experiment_id": plan.m14_experiment_id,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failed_runs.append(err_rec)
            replicate_outcomes.append(err_rec)
            print(f"[M15] Rep {r_idx} FAILED: {err_rec['error']}", flush=True)

    stats = compute_m15_statistical_analysis(replicate_outcomes)
    written = write_m15_bundle(
        bundle_dir=bundle_dir,
        experiment_id=experiment_id,
        git_info=git_info,
        device_str=str(device),
        replicate_outcomes=replicate_outcomes,
        failed_runs=failed_runs,
        stats=stats,
    )
    print(f"[M15] Bundle saved to {bundle_dir}", flush=True)
    if "primary_endpoint" in stats:
        pe = stats["primary_endpoint"]["analysis"]
        ds = pe["paired_diff"]
        print(
            f"[M15] PRIMARY ENDPOINT (similarity - baseline Ep5 probe acc): "
            f"mean={ds['mean']:+.3f} ± {ds['std']:.3f} pp | 95% CI [{ds['ci95_lower']:+.3f}, {ds['ci95_upper']:+.3f}] | "
            f"t={pe['paired_t_statistic']:.2f}, p={pe['paired_t_pvalue']:.4f}, "
            f"sign_flip_p={pe['sign_flip_test']['two_sided_pvalue']:.4f}",
            flush=True,
        )
    return 0 if not failed_runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
