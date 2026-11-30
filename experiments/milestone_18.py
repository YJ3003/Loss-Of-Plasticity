"""Milestone 18 runner: unified 4-arm comparative intervention experiment driver.

Ready for M19 (n=2 pilot) and M20 (n=5 confirmatory) execution without changing
algorithm code. Supports:
- Independent arm selection (`--arm vanilla|redo|cbp|utility_redundancy|all`).
- Separate deterministic seed plans for pilot (`cohort="pilot"`) and
  confirmatory (`cohort="confirmatory"`) disjoint from M9-M16 seeds.
- Full sequential history training across 10 Permuted MNIST tasks under Adam
  (lr=0.001, batch_size=64, 5 epochs/task), plus multi-probe plasticity
  evaluation at H0, H4, and H9 against matched fresh references.
- Per-(arm, replicate) resume safety (`--resume`), runtime/RSS logging,
  replacement event/interval accounting, and paired statistical comparisons.

Note: M18 creates and offline-tests this infrastructure; full MNIST pilot and
confirmatory runs are intentionally deferred to M19 and M20.
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any

import numpy as np
import torch

from experiments.milestone_14 import M14_EVAL_STEPS, derive_replicate_seed_plan
from experiments.milestone_15 import derive_m15_seed_tuple
from research.analysis.plasticity_metrics import (
    compare_probe_curves,
    compute_curve_metrics,
    evaluate_sub_epoch_probe,
    run_confirmatory_paired_analysis,
)
from research.datasets.mnist import (
    DEFAULT_DATA_DIR,
    MNIST_MEAN,
    MNIST_NUM_CLASSES,
    MNIST_STD,
    MNISTConfig,
    load_mnist,
)
from research.datasets.permuted_mnist import (
    PermutedImageDataset,
    PermutedMNISTConfig,
    create_permuted_mnist_tasks_from_datasets,
    generate_task_permutation,
)
from research.datasets.tasks import ContinualTask
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    get_device_info,
    get_git_reproducibility_info,
    resolve_device,
    set_seed,
)
from research.training.baseline import DEFAULT_CHECKPOINT_DIR, load_model_from_checkpoint
from research.training.continual import DEFAULT_RESULTS_DIR, SequentialTrainingConfig
from research.training.online_interventions import (
    SUPPORTED_INTERVENTION_ARMS,
    OnlineInterventionConfig,
    run_online_intervention_experiment,
    validate_arm_name,
)
from research.training.plasticity_probe import train_probe_condition


PROJECT_ROOT = Path(__file__).resolve().parents[1]
M18_PILOT_MASTER_SEED: int = 19_000
M18_CONFIRMATORY_MASTER_SEED: int = 20_000
M18_PROBE_STAGES: tuple[int, ...] = (0, 4, 9)
M18_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.97)


@dataclass(frozen=True)
class ComparativeReplicateSeedSpec:
    """Isolated 7-source replicate seed specification shared across all 4 arms."""

    cohort: str
    replicate_index: int
    master_seed: int
    history_model_init_seed: int
    history_perm_seed: int
    history_data_order_seed: int
    intervention_reset_seed: int
    probe_fresh_init_seeds: tuple[int, ...]
    probe_shuffle_seeds: tuple[int, ...]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort,
            "replicate_index": int(self.replicate_index),
            "master_seed": int(self.master_seed),
            "history_model_init_seed": int(self.history_model_init_seed),
            "history_perm_seed": int(self.history_perm_seed),
            "history_data_order_seed": int(self.history_data_order_seed),
            "intervention_reset_seed": int(self.intervention_reset_seed),
            "probe_fresh_init_seeds": [int(x) for x in self.probe_fresh_init_seeds],
            "probe_shuffle_seeds": [int(x) for x in self.probe_shuffle_seeds],
        }


@dataclass(frozen=True)
class ProbeTaskSpec:
    """Deterministic specification for one independent Permuted MNIST probe task."""

    probe_index: int
    probe_id: str
    probe_perm_seed: int
    permutation_sha256: str
    fixed_points: int
    permutation: tuple[int, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "probe_index": int(self.probe_index),
            "probe_id": self.probe_id,
            "probe_perm_seed": int(self.probe_perm_seed),
            "permutation_sha256": self.permutation_sha256,
            "fixed_points": int(self.fixed_points),
        }


def collect_prior_hashes_and_seeds(
    *,
    num_pixels: int = 784,
    num_replicates: int = 5,
) -> tuple[set[str], set[int]]:
    """Collect all M9-M16 permutation SHA-256 digests and integer seeds without matplotlib."""
    m14_specs = derive_replicate_seed_plan(num_replicates=num_replicates)
    excluded_hashes: set[str] = set()
    used_seeds: set[int] = {42, 43, 44, 10042, 20042}
    used_m15: set[int] = set()

    for r_idx, sp in enumerate(m14_specs, start=1):
        used_seeds.update(
            [
                sp.history_model_init_seed,
                sp.history_perm_seed,
                sp.history_data_order_seed,
                sp.probe_perm_seed,
                sp.probe_shuffle_seed,
                sp.fresh_init_seed,
            ]
        )
        seen_h: set[str] = set()
        for t in range(10):
            _, digest, _ = generate_task_permutation(
                num_pixels, sp.history_perm_seed, t, seen_hashes=seen_h
            )
            seen_h.add(digest)
            excluded_hashes.add(digest)
        _, p_digest, _ = generate_task_permutation(
            num_pixels, sp.probe_perm_seed, 1, seen_hashes=seen_h
        )
        excluded_hashes.add(p_digest)

        s1, s2, s3, used_m15 = derive_m15_seed_tuple(r_idx, used_seeds=used_m15)
        used_seeds.update([s1, s2, s3])

    # Reserve M16 5-probe & (r, p) block seeds as well (M16_MASTER_SEED = 16_000).
    for p_idx in range(5):
        salt = 0
        while True:
            p_seed = int(
                np.random.default_rng(
                    np.random.SeedSequence([16_000, 0, p_idx, salt])
                ).integers(100_000, 999_999_999)
            )
            if p_seed not in used_seeds:
                _, p_dig, _ = generate_task_permutation(
                    num_pixels=num_pixels,
                    seed=p_seed,
                    task_index=1,
                    seen_hashes=excluded_hashes,
                )
                used_seeds.add(p_seed)
                excluded_hashes.add(p_dig)
                break
            salt += 1

    for r_idx in range(1, num_replicates + 1):
        for p_idx in range(5):
            for tag in (1, 2):
                salt = 0
                while True:
                    val = int(
                        np.random.default_rng(
                            np.random.SeedSequence([16_000, r_idx, p_idx, tag, salt])
                        ).integers(100_000, 999_999_999)
                    )
                    if val not in used_seeds:
                        used_seeds.add(val)
                        break
                    salt += 1

    return excluded_hashes, used_seeds


def build_probe_task_from_spec(
    spec: ProbeTaskSpec,
    *,
    train_dataset: Any,
    test_dataset: Any,
    normalize: bool = True,
) -> ContinualTask:
    """Construct a zero-copy ``ContinualTask`` from a pre-verified ``ProbeTaskSpec``."""
    perm = torch.tensor(spec.permutation, dtype=torch.int64)
    permuted_train = PermutedImageDataset(train_dataset, perm)
    permuted_test = PermutedImageDataset(test_dataset, perm)
    sample_img, _ = train_dataset[0]
    image_shape = tuple(int(dim) for dim in sample_img.shape)

    return ContinualTask(
        task_id=spec.probe_id,
        task_index=spec.probe_index,
        train_dataset=permuted_train,
        test_dataset=permuted_test,
        classes=tuple(range(MNIST_NUM_CLASSES)),
        image_shape=image_shape,
        transform_info={
            "type": "pixel_permutation",
            "is_identity": False,
            "is_probe_task": True,
            "num_pixels": len(spec.permutation),
            "fixed_points": spec.fixed_points,
            "probe_seed": int(spec.probe_perm_seed),
            "permutation_sha256": spec.permutation_sha256,
            "permutation": list(spec.permutation),
        },
        metadata={
            "benchmark": "PermutedMNIST_M18ProbeBattery",
            "description": f"M18/M19/M20 fixed independent probe {spec.probe_id} (seed={spec.probe_perm_seed})",
            "normalization": {
                "enabled": normalize,
                "mean": list(MNIST_MEAN) if normalize else None,
                "std": list(MNIST_STD) if normalize else None,
            },
        },
        task_config={
            "probe_seed": int(spec.probe_perm_seed),
            "normalize": normalize,
        },
    )


def derive_comparative_seed_and_probe_plan(
    *,
    cohort: str = "pilot",
    num_replicates: int | None = None,
    num_probes: int = 3,
    num_pixels: int = 784,
) -> tuple[tuple[ProbeTaskSpec, ...], tuple[ComparativeReplicateSeedSpec, ...]]:
    """Derive disjoint probe battery and replicate seed specs for pilot or confirmatory."""
    if cohort not in ("pilot", "confirmatory"):
        raise ValueError(f"cohort must be 'pilot' or 'confirmatory', got {cohort!r}.")
    n_rep = (2 if cohort == "pilot" else 5) if num_replicates is None else int(num_replicates)
    master = M18_PILOT_MASTER_SEED if cohort == "pilot" else M18_CONFIRMATORY_MASTER_SEED

    prior_hashes, used_seeds = collect_prior_hashes_and_seeds(
        num_pixels=num_pixels, num_replicates=5
    )

    # Also reserve pilot seeds so confirmatory cohort never overlaps pilot.
    def _draw_from(seed_base: int, rep: int, tag: int) -> int:
        s = 0
        while True:
            val = int(
                np.random.default_rng(
                    np.random.SeedSequence([seed_base, rep, tag, s])
                ).integers(100_000, 999_999_999)
            )
            if val not in used_seeds:
                used_seeds.add(val)
                return val
            s += 1

    if cohort == "confirmatory":
        # Reserve pilot stream first.
        for pr in range(1, 3):
            for tag in range(1, 20):
                _draw_from(M18_PILOT_MASTER_SEED, pr, tag)

    # Generate fixed unseen probe battery for this cohort.
    probe_specs: list[ProbeTaskSpec] = []
    for p_idx in range(num_probes):
        salt = 0
        while True:
            p_seed = int(
                np.random.default_rng(
                    np.random.SeedSequence([master, 0, p_idx, salt])
                ).integers(100_000, 999_999_999)
            )
            if p_seed not in used_seeds:
                perm, digest, fp = generate_task_permutation(
                    num_pixels=num_pixels,
                    seed=p_seed,
                    task_index=1,
                    seen_hashes=prior_hashes,
                )
                used_seeds.add(p_seed)
                prior_hashes.add(digest)
                probe_specs.append(
                    ProbeTaskSpec(
                        probe_index=p_idx,
                        probe_id=f"{cohort}_probe_{p_idx}",
                        probe_perm_seed=p_seed,
                        permutation_sha256=digest,
                        fixed_points=int(fp),
                        permutation=tuple(int(x) for x in perm.tolist()),
                    )
                )
                break
            salt += 1

    rep_specs: list[ComparativeReplicateSeedSpec] = []
    for r in range(1, n_rep + 1):
        rep_specs.append(
            ComparativeReplicateSeedSpec(
                cohort=cohort,
                replicate_index=r,
                master_seed=master,
                history_model_init_seed=_draw_from(master, r, 1),
                history_perm_seed=_draw_from(master, r, 2),
                history_data_order_seed=_draw_from(master, r, 3),
                intervention_reset_seed=_draw_from(master, r, 4),
                probe_fresh_init_seeds=tuple(
                    _draw_from(master, r, 100 + p_i) for p_i in range(num_probes)
                ),
                probe_shuffle_seeds=tuple(
                    _draw_from(master, r, 200 + p_i) for p_i in range(num_probes)
                ),
            )
        )
    return tuple(probe_specs), tuple(rep_specs)


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def run_arm_replicate(
    *,
    arm_name: str,
    rep_spec: ComparativeReplicateSeedSpec,
    probe_specs: tuple[ProbeTaskSpec, ...],
    mnist_bundle: Any,
    bundle_dir: Path,
    checkpoint_dir: Path,
    results_dir: Path,
    device: torch.device,
    num_tasks: int = 10,
    epochs_per_task: int = 5,
    probe_epochs: int = 5,
    batch_size: int = 64,
    test_batch_size: int = 256,
    learning_rate: float = 0.001,
    probe_stage_indices: tuple[int, ...] = M18_PROBE_STAGES,
    eval_steps: tuple[int, ...] = M14_EVAL_STEPS,
    hidden_dim: int = 256,
    run_probes: bool = True,
    intervention_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one (arm, replicate) sequential training + multi-probe evaluation."""
    arm = validate_arm_name(arm_name)
    rep_idx = rep_spec.replicate_index
    start_wall = time.perf_counter()

    history_seq = create_permuted_mnist_tasks_from_datasets(
        train_dataset=mnist_bundle.train_dataset,
        test_dataset=mnist_bundle.test_dataset,
        config=PermutedMNISTConfig(
            num_tasks=num_tasks,
            seed=rep_spec.history_perm_seed,
            normalize=True,
        ),
    )

    seq_cfg = SequentialTrainingConfig(
        num_tasks=num_tasks,
        epochs_per_task=epochs_per_task,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        learning_rate=learning_rate,
        optimizer_name="adam",
        hidden_dim=hidden_dim,
        seed=rep_spec.history_data_order_seed,
        model_init_seed=rep_spec.history_model_init_seed,
        data_order_seed=rep_spec.history_data_order_seed,
        deterministic=True,
        device=str(device),
        eval_train_end_of_epoch=True,
        checkpoint_dir=checkpoint_dir,
        results_dir=results_dir,
    )
    int_kwargs = {
        "arm": arm,
        "reset_seed": rep_spec.intervention_reset_seed,
        **(intervention_overrides or {}),
    }
    int_cfg = OnlineInterventionConfig(**int_kwargs)

    seq_result, engine = run_online_intervention_experiment(
        task_sequence=history_seq,
        config=seq_cfg,
        intervention_config=int_cfg,
        experiment_prefix=f"m18_{rep_spec.cohort}_rep{rep_idx}",
    )

    probe_results: dict[str, Any] = {}
    probe_wall_sec = 0.0
    if run_probes:
        p_t0 = time.perf_counter()
        valid_stages = [s for s in probe_stage_indices if s < num_tasks]
        for p_idx, p_spec in enumerate(probe_specs):
            probe_task = build_probe_task_from_spec(
                p_spec,
                train_dataset=mnist_bundle.train_dataset,
                test_dataset=mnist_bundle.test_dataset,
                normalize=True,
            )
            shuf_seed = rep_spec.probe_shuffle_seeds[p_idx]
            fresh_seed = rep_spec.probe_fresh_init_seeds[p_idx]

            # Paired fresh reference for this (replicate, probe)
            fr_tr, fr_te = probe_task.make_dataloaders(
                batch_size=batch_size,
                test_batch_size=test_batch_size,
                shuffle_train=True,
                shuffle_test=False,
                seed=shuf_seed,
            )
            set_seed(seed=fresh_seed, deterministic=True, device=device)
            fr_model = BaselineMLP(
                input_dim=int(np.prod(probe_task.image_shape)),
                hidden_dim=hidden_dim,
                output_dim=probe_task.num_classes,
            )
            fr_curve = train_probe_condition(
                model=fr_model,
                probe_train_loader=fr_tr,
                probe_test_loader=fr_te,
                condition="fresh_reference",
                init_seed=fresh_seed,
                learning_rate=learning_rate,
                probe_epochs=probe_epochs,
                accuracy_thresholds=M18_THRESHOLDS,
                device=device,
                optimizer_name="adam",
            )

            stage_map: dict[str, Any] = {}
            for st in valid_stages:
                ckpt_path = seq_result.checkpoint_paths[st]
                exp_model, _ = load_model_from_checkpoint(ckpt_path, device=device)
                ex_tr, ex_te = probe_task.make_dataloaders(
                    batch_size=batch_size,
                    test_batch_size=test_batch_size,
                    shuffle_train=True,
                    shuffle_test=False,
                    seed=shuf_seed,
                )
                set_seed(seed=shuf_seed, deterministic=True, device=device)
                exp_curve = train_probe_condition(
                    model=exp_model,
                    probe_train_loader=ex_tr,
                    probe_test_loader=ex_te,
                    condition=f"experienced_H{st}",
                    init_seed=None,
                    learning_rate=learning_rate,
                    probe_epochs=probe_epochs,
                    accuracy_thresholds=M18_THRESHOLDS,
                    device=device,
                    optimizer_name="adam",
                )
                sub_model, _ = load_model_from_checkpoint(ckpt_path, device=device)
                sub_tr, sub_te = probe_task.make_dataloaders(
                    batch_size=batch_size,
                    test_batch_size=test_batch_size,
                    shuffle_train=True,
                    shuffle_test=False,
                    seed=shuf_seed,
                )
                set_seed(seed=shuf_seed, deterministic=True, device=device)
                sub_pts, _ = evaluate_sub_epoch_probe(
                    sub_model,
                    sub_tr,
                    sub_te,
                    learning_rate=learning_rate,
                    optimizer_name="adam",
                    eval_steps=eval_steps,
                    device=device,
                )
                comp = compare_probe_curves(
                    exp_curve.epochs, fr_curve.epochs, thresholds=M18_THRESHOLDS
                )
                stage_map[f"H{st}"] = {
                    "experienced_curve": exp_curve.to_serializable(),
                    "comparison_vs_fresh": comp.to_serializable(),
                    "sub_epoch_points": [pt.to_serializable() for pt in sub_pts],
                }

            probe_results[p_spec.probe_id] = {
                "fresh_reference_curve": fr_curve.to_serializable(),
                "fresh_reference_metrics": compute_curve_metrics(
                    fr_curve.epochs, condition="fresh_reference", thresholds=M18_THRESHOLDS
                ).to_serializable(),
                "stages": stage_map,
            }
        probe_wall_sec = time.perf_counter() - p_t0

    total_wall = time.perf_counter() - start_wall
    return {
        "status": "completed",
        "arm": arm,
        "replicate_index": rep_idx,
        "experiment_id": seq_result.experiment_id,
        "results_dir": seq_result.results_dir,
        "seed_spec": rep_spec.to_serializable(),
        "intervention_config": int_cfg.to_serializable(),
        "intervention_accounting": engine.accounting_summary(),
        "seen_tasks_mean_accuracy": float(seq_result.stages[-1].seen_tasks_mean_accuracy),
        "prior_tasks_forgetting": (
            None
            if seq_result.forgetting.mean_forgetting_prior_tasks is None
            else float(seq_result.forgetting.mean_forgetting_prior_tasks)
        ),
        "probe_results": probe_results,
        "runtime_sec": {
            "history_elapsed_sec": float(seq_result.total_elapsed_time_sec),
            "intervention_overhead_sec": float(engine.total_intervention_time_sec),
            "probe_wall_sec": float(probe_wall_sec),
            "total_wall_sec": float(total_wall),
        },
        "peak_rss_mb": float(_peak_rss_mb()),
    }


def compute_comparative_bundle_statistics(
    arm_runs: list[dict[str, Any]],
    *,
    stage_key: str = "H9",
) -> dict[str, Any]:
    """Compute paired replicate-level comparisons against Arm A (vanilla) and Arm C (cbp)."""
    by_arm_rep: dict[tuple[str, int], dict[str, Any]] = {
        (r["arm"], int(r["replicate_index"])): r
        for r in arm_runs
        if r.get("status") == "completed"
    }
    arms = [a for a in SUPPORTED_INTERVENTION_ARMS if any(k[0] == a for k in by_arm_rep)]
    reps = sorted({k[1] for k in by_arm_rep})

    def _rep_probe_mean(run: dict[str, Any], field: str) -> float | None:
        pr = run.get("probe_results", {})
        if not pr:
            return None
        vals = [
            float(p_d["stages"][stage_key]["comparison_vs_fresh"][field])
            for p_d in pr.values()
            if stage_key in p_d.get("stages", {})
        ]
        return float(np.mean(vals)) if vals else None

    paired: dict[str, Any] = {}
    if len(reps) >= 2:
        for ref_arm in ("vanilla", "cbp"):
            if ref_arm not in arms:
                continue
            for test_arm in arms:
                if test_arm == ref_arm:
                    continue
                pair_name = f"{test_arm}_minus_{ref_arm}"
                block: dict[str, Any] = {}
                for field in ("epoch_1_accuracy_gap_pp", "final_accuracy_gap_pp", "post_start_mean_accuracy_gap_pp"):
                    left_vals = [_rep_probe_mean(by_arm_rep[(test_arm, r)], field) for r in reps if (test_arm, r) in by_arm_rep and (ref_arm, r) in by_arm_rep]
                    right_vals = [_rep_probe_mean(by_arm_rep[(ref_arm, r)], field) for r in reps if (test_arm, r) in by_arm_rep and (ref_arm, r) in by_arm_rep]
                    if len(left_vals) >= 2 and all(v is not None for v in left_vals + right_vals):
                        block[field] = run_confirmatory_paired_analysis(left_vals, right_vals, bootstrap_seed=18500).to_serializable()  # type: ignore[arg-type]
                ret_l = [100.0 * float(by_arm_rep[(test_arm, r)]["seen_tasks_mean_accuracy"]) for r in reps if (test_arm, r) in by_arm_rep and (ref_arm, r) in by_arm_rep]
                ret_r = [100.0 * float(by_arm_rep[(ref_arm, r)]["seen_tasks_mean_accuracy"]) for r in reps if (test_arm, r) in by_arm_rep and (ref_arm, r) in by_arm_rep]
                if len(ret_l) >= 2:
                    block["seen_tasks_mean_accuracy_pp"] = run_confirmatory_paired_analysis(ret_l, ret_r, bootstrap_seed=18550).to_serializable()
                paired[pair_name] = block

    return {"arms": arms, "replicates": reps, "stage_key": stage_key, "paired_comparisons": paired}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M18/M19/M20 4-arm comparative runner.")
    parser.add_argument("--arm", type=str, default="all", choices=[*SUPPORTED_INTERVENTION_ARMS, "all"])
    parser.add_argument("--cohort", type=str, default="pilot", choices=["pilot", "confirmatory"])
    parser.add_argument("--num-replicates", type=int, default=None)
    parser.add_argument("--num-probes", type=int, default=3)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    arms_to_run = list(SUPPORTED_INTERVENTION_ARMS) if args.arm == "all" else [args.arm]
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle_dir = (
        Path(args.bundle_dir)
        if args.bundle_dir is not None
        else Path(DEFAULT_RESULTS_DIR) / f"milestone_{args.cohort}_{ts_tag}"
    )
    runs_dir = bundle_dir / "arm_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    failures_path = bundle_dir / "failed_runs.json"

    probe_specs, rep_specs = derive_comparative_seed_and_probe_plan(
        cohort=args.cohort,
        num_replicates=args.num_replicates,
        num_probes=args.num_probes,
    )
    mnist_bundle = load_mnist(
        MNISTConfig(data_dir=DEFAULT_DATA_DIR, download=False, normalize=True, seed=42)
    )
    device = resolve_device(args.device)
    git_info = get_git_reproducibility_info(PROJECT_ROOT)

    arm_outputs: list[dict[str, Any]] = []
    failed_runs: list[dict[str, Any]] = (
        json.loads(failures_path.read_text(encoding="utf-8"))
        if args.resume and failures_path.exists()
        else []
    )

    for arm in arms_to_run:
        for rep_sp in rep_specs:
            run_file = runs_dir / f"{arm}_rep{rep_sp.replicate_index}.json"
            if args.resume and run_file.exists():
                cached = json.loads(run_file.read_text(encoding="utf-8"))
                if cached.get("status") == "completed":
                    arm_outputs.append(cached)
                    continue
            try:
                out = run_arm_replicate(
                    arm_name=arm,
                    rep_spec=rep_sp,
                    probe_specs=probe_specs,
                    mnist_bundle=mnist_bundle,
                    bundle_dir=bundle_dir,
                    checkpoint_dir=Path(DEFAULT_CHECKPOINT_DIR),
                    results_dir=Path(DEFAULT_RESULTS_DIR),
                    device=device,
                    run_probes=not args.skip_probes,
                )
                tmp = run_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
                tmp.replace(run_file)
                arm_outputs.append(out)
            except Exception as exc:
                err = {"arm": arm, "replicate": rep_sp.replicate_index, "error": repr(exc)}
                failed_runs.append(err)
                failures_path.write_text(json.dumps(failed_runs, indent=2) + "\n", encoding="utf-8")

    stats = compute_comparative_bundle_statistics(arm_outputs)
    manifest = {
        "cohort": args.cohort,
        "git_reproducibility": git_info,
        "device": str(device),
        "probe_battery": [p.to_metadata_dict() for p in probe_specs],
        "seed_plan": [r.to_serializable() for r in rep_specs],
        "completed_runs": len(arm_outputs),
        "failed_runs": failed_runs,
        "statistical_summary": stats,
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if not failed_runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
