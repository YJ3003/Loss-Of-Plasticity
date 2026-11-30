"""Milestone 16 experiment: phenomenon validation & probe-battery characterization.

Evaluates whether the history-associated operational adaptation deficit observed in
Milestone 14 persists across a fixed battery of five independently generated
Permuted MNIST probe tasks (`probe_0`..`probe_4`) across the five existing M14
Adam (lr=0.001) history replicates at stages H0, H4, and H9.

Strictly observational:
- Reuses all 15 verified M14 Adam checkpoints read-only (verified by SHA-256).
- Zero neuron recycling, parameter mutation, or post-hoc threshold tuning.
- Supports atomic per-(replicate, probe) JSON persistence and `--resume`.
- Primary statistical unit is the n=5 history replicate (5 probes averaged within
  each replicate before paired Student-t and exact 2^5 sign-flip inference).
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from experiments.milestone_14 import (
    M14_EVAL_STEPS,
    ReplicateSeedSpec,
    derive_replicate_seed_plan,
)
from experiments.milestone_15 import (
    M15_DEFAULT_M14_BUNDLE,
    derive_m15_seed_tuple,
)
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
from research.training.baseline import load_model_from_checkpoint
from research.training.continual import DEFAULT_RESULTS_DIR
from research.training.neuron_recycling import sha256_file
from research.training.plasticity_probe import ProbeEpochPoint, train_probe_condition


PROJECT_ROOT = Path(__file__).resolve().parents[1]
M16_MASTER_SEED: int = 16_000
M16_NUM_PROBES: int = 5
M16_STAGE_INDICES: tuple[int, ...] = (0, 4, 9)
M16_PROBE_EPOCHS: int = 5
M16_BATCH_SIZE: int = 64
M16_TEST_BATCH_SIZE: int = 256
M16_LEARNING_RATE: float = 0.001
M16_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.97)
M16_PROBE_IDS: tuple[str, ...] = tuple(f"probe_{i}" for i in range(M16_NUM_PROBES))


@dataclass(frozen=True)
class M16ProbeSpec:
    """Preregistered deterministic specification for one independent probe task."""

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


@dataclass(frozen=True)
class M16BlockSeedSpec:
    """Isolated seeds for one (history_replicate r, probe_index p) pairing."""

    replicate_index: int
    probe_index: int
    fresh_init_seed: int
    probe_shuffle_seed: int

    def to_serializable(self) -> dict[str, int]:
        return {k: int(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class M16HistoryProvenance:
    """Verified M14 source checkpoint provenance for one history replicate."""

    replicate_index: int
    m14_experiment_id: str
    m14_seed_spec: ReplicateSeedSpec
    stage_checkpoints: dict[int, str]
    stage_sha256: dict[int, str]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "replicate_index": int(self.replicate_index),
            "m14_experiment_id": self.m14_experiment_id,
            "m14_seed_spec": self.m14_seed_spec.to_serializable(),
            "stage_checkpoints": {str(k): v for k, v in self.stage_checkpoints.items()},
            "stage_sha256": {str(k): v for k, v in self.stage_sha256.items()},
        }


def collect_prior_hashes_and_seeds(
    *,
    num_pixels: int = 784,
    num_replicates: int = 5,
) -> tuple[set[str], set[int]]:
    """Collect all prior M9-M15 permutation SHA-256 digests and integer seeds."""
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

    return excluded_hashes, used_seeds


def derive_m16_probe_and_block_plan(
    *,
    num_replicates: int = 5,
    num_probes: int = M16_NUM_PROBES,
    num_pixels: int = 784,
    master_seed: int = M16_MASTER_SEED,
) -> tuple[tuple[M16ProbeSpec, ...], dict[tuple[int, int], M16BlockSeedSpec], set[str]]:
    """Deterministically derive the fixed probe battery and all (r, p) pairing seeds."""
    if isinstance(num_replicates, bool) or num_replicates < 1:
        raise ValueError(f"num_replicates must be >= 1, got {num_replicates!r}.")
    if isinstance(num_probes, bool) or num_probes < 1:
        raise ValueError(f"num_probes must be >= 1, got {num_probes!r}.")

    excluded_hashes, used_seeds = collect_prior_hashes_and_seeds(
        num_pixels=num_pixels,
        num_replicates=max(5, num_replicates),
    )

    probes: list[M16ProbeSpec] = []
    for p_idx in range(num_probes):
        salt = 0
        while True:
            rng = np.random.default_rng(
                np.random.SeedSequence([master_seed, 0, p_idx, salt])
            )
            p_seed = int(rng.integers(100_000, 999_999_999))
            if p_seed not in used_seeds:
                perm, digest, fp = generate_task_permutation(
                    num_pixels=num_pixels,
                    seed=p_seed,
                    task_index=1,
                    seen_hashes=excluded_hashes,
                )
                used_seeds.add(p_seed)
                excluded_hashes.add(digest)
                probes.append(
                    M16ProbeSpec(
                        probe_index=p_idx,
                        probe_id=f"probe_{p_idx}",
                        probe_perm_seed=p_seed,
                        permutation_sha256=digest,
                        fixed_points=int(fp),
                        permutation=tuple(int(x) for x in perm.tolist()),
                    )
                )
                break
            salt += 1

    block_seeds: dict[tuple[int, int], M16BlockSeedSpec] = {}
    for r_idx in range(1, num_replicates + 1):
        for p_idx in range(num_probes):
            def _draw(tag: int) -> int:
                s = 0
                while True:
                    rng = np.random.default_rng(
                        np.random.SeedSequence([master_seed, r_idx, p_idx, tag, s])
                    )
                    val = int(rng.integers(100_000, 999_999_999))
                    if val not in used_seeds:
                        used_seeds.add(val)
                        return val
                    s += 1

            block_seeds[(r_idx, p_idx)] = M16BlockSeedSpec(
                replicate_index=r_idx,
                probe_index=p_idx,
                fresh_init_seed=_draw(1),
                probe_shuffle_seed=_draw(2),
            )

    return tuple(probes), block_seeds, excluded_hashes


def build_probe_task_from_spec(
    spec: M16ProbeSpec,
    *,
    train_dataset: Any,
    test_dataset: Any,
    normalize: bool = True,
) -> ContinualTask:
    """Construct a zero-copy ``ContinualTask`` from a pre-verified ``M16ProbeSpec``."""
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
            "benchmark": "PermutedMNIST_M16ProbeBattery",
            "description": f"M16 fixed independent probe {spec.probe_id} (seed={spec.probe_perm_seed})",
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


def load_m14_history_provenance(
    m14_bundle_dir: Path | str = M15_DEFAULT_M14_BUNDLE,
    *,
    num_replicates: int = 5,
    stage_indices: tuple[int, ...] = M16_STAGE_INDICES,
) -> tuple[M16HistoryProvenance, ...]:
    """Load and SHA-256 verify M14 H0/H4/H9 Adam checkpoints across replicates."""
    bundle_path = Path(m14_bundle_dir)
    manifest_path = bundle_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"M14 manifest not found at {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replicates = manifest.get("replicates", {})
    m14_specs = derive_replicate_seed_plan(num_replicates=num_replicates)

    provenances: list[M16HistoryProvenance] = []
    for r_idx in range(1, num_replicates + 1):
        key = f"adam_rep{r_idx}"
        if key not in replicates:
            raise KeyError(f"Missing {key!r} in {manifest_path}.")
        rep_entry = replicates[key]
        if rep_entry.get("status") != "completed":
            raise RuntimeError(f"M14 replicate {key} status is {rep_entry.get('status')!r}.")

        summary_path = Path(rep_entry["results_dir"]) / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing M14 summary at {summary_path}.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        ckpt_paths = summary["checkpoint_paths"]

        stage_ckpts: dict[int, str] = {}
        stage_shas: dict[int, str] = {}
        for st in stage_indices:
            p = Path(ckpt_paths[st])
            if not p.exists():
                raise FileNotFoundError(f"Missing H{st} checkpoint for rep{r_idx} at {p}.")
            stage_ckpts[st] = str(p)
            stage_shas[st] = sha256_file(p)

        provenances.append(
            M16HistoryProvenance(
                replicate_index=r_idx,
                m14_experiment_id=str(rep_entry["experiment_id"]),
                m14_seed_spec=m14_specs[r_idx - 1],
                stage_checkpoints=stage_ckpts,
                stage_sha256=stage_shas,
            )
        )
    return tuple(provenances)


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


def _peak_rss_mb() -> float:
    """Return process max RSS in MB (macOS ru_maxrss is in bytes; Linux is KiB)."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def run_single_m16_block(
    provenance: M16HistoryProvenance,
    probe_spec: M16ProbeSpec,
    block_seed: M16BlockSeedSpec,
    *,
    mnist_bundle: Any,
    device: torch.device,
    stage_indices: tuple[int, ...] = M16_STAGE_INDICES,
    probe_epochs: int = M16_PROBE_EPOCHS,
    batch_size: int = M16_BATCH_SIZE,
    test_batch_size: int = M16_TEST_BATCH_SIZE,
    learning_rate: float = M16_LEARNING_RATE,
    thresholds: tuple[float, ...] = M16_THRESHOLDS,
    eval_steps: tuple[int, ...] = M14_EVAL_STEPS,
    hidden_dim: int = 256,
) -> dict[str, Any]:
    """Execute one complete `(replicate r, probe p)` pairing block cleanly."""
    r_idx = provenance.replicate_index
    p_idx = probe_spec.probe_index
    block_start = time.perf_counter()

    # 1. Verify all reused source checkpoints before loading.
    for st in stage_indices:
        cur_sha = sha256_file(provenance.stage_checkpoints[st])
        if cur_sha != provenance.stage_sha256[st]:
            raise RuntimeError(
                f"Source checkpoint SHA mismatch before rep{r_idx} H{st}: {cur_sha} != {provenance.stage_sha256[st]}"
            )

    # 2. Build deterministic probe task (read-only zero-copy wrapper over loaded MNIST splits).
    probe_task = build_probe_task_from_spec(
        probe_spec,
        train_dataset=mnist_bundle.train_dataset,
        test_dataset=mnist_bundle.test_dataset,
        normalize=True,
    )
    sample_img, _ = probe_task.train_dataset[0]
    input_dim = int(sample_img.numel())
    output_dim = int(probe_task.num_classes)

    # 3. Train matched fresh reference (reused cleanly across H0, H4, H9 per M14 fresh_seed_mode="fixed").
    fr_tr_loader, fr_te_loader = probe_task.make_dataloaders(
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        shuffle_train=True,
        shuffle_test=False,
        seed=block_seed.probe_shuffle_seed,
    )
    set_seed(seed=block_seed.fresh_init_seed, deterministic=True, device=device)
    fresh_model = BaselineMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    fresh_start = time.perf_counter()
    fresh_curve = train_probe_condition(
        model=fresh_model,
        probe_train_loader=fr_tr_loader,
        probe_test_loader=fr_te_loader,
        condition="fresh_reference",
        init_seed=block_seed.fresh_init_seed,
        learning_rate=learning_rate,
        probe_epochs=probe_epochs,
        accuracy_thresholds=thresholds,
        device=device,
        optimizer_name="adam",
    )
    fresh_probe_sec = time.perf_counter() - fresh_start

    # Fresh sub-epoch Epoch-1 run (independent fresh model init from exact same seed).
    fr_sub_tr, fr_sub_te = probe_task.make_dataloaders(
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        shuffle_train=True,
        shuffle_test=False,
        seed=block_seed.probe_shuffle_seed,
    )
    set_seed(seed=block_seed.fresh_init_seed, deterministic=True, device=device)
    fresh_sub_model = BaselineMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    fresh_sub_pts, fresh_sub_sec = evaluate_sub_epoch_probe(
        fresh_sub_model,
        fr_sub_tr,
        fr_sub_te,
        learning_rate=learning_rate,
        optimizer_name="adam",
        eval_steps=eval_steps,
        device=device,
    )

    fresh_metrics = compute_curve_metrics(
        fresh_curve.epochs, condition="fresh_reference", thresholds=thresholds
    )

    # 4. Train experienced stages H0, H4, H9 sequentially from fresh checkpoint reads.
    stages_out: dict[str, Any] = {}
    for st in stage_indices:
        ckpt_path = provenance.stage_checkpoints[st]
        exp_model, _ = load_model_from_checkpoint(ckpt_path, device=device)
        exp_tr_loader, exp_te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=block_seed.probe_shuffle_seed,
        )
        exp_start = time.perf_counter()
        set_seed(seed=block_seed.probe_shuffle_seed, deterministic=True, device=device)
        exp_curve = train_probe_condition(
            model=exp_model,
            probe_train_loader=exp_tr_loader,
            probe_test_loader=exp_te_loader,
            condition=f"experienced_H{st}",
            init_seed=None,
            learning_rate=learning_rate,
            probe_epochs=probe_epochs,
            accuracy_thresholds=thresholds,
            device=device,
            optimizer_name="adam",
        )
        exp_probe_sec = time.perf_counter() - exp_start

        # Experienced sub-epoch Epoch-1 run from fresh untouched read of ckpt_path.
        sub_model, _ = load_model_from_checkpoint(ckpt_path, device=device)
        sub_tr_loader, sub_te_loader = probe_task.make_dataloaders(
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=block_seed.probe_shuffle_seed,
        )
        set_seed(seed=block_seed.probe_shuffle_seed, deterministic=True, device=device)
        exp_sub_pts, exp_sub_sec = evaluate_sub_epoch_probe(
            sub_model,
            sub_tr_loader,
            sub_te_loader,
            learning_rate=learning_rate,
            optimizer_name="adam",
            eval_steps=eval_steps,
            device=device,
        )

        comp = compare_probe_curves(
            exp_curve.epochs,
            fresh_curve.epochs,
            thresholds=thresholds,
        )
        stages_out[f"H{st}"] = {
            "stage_index": int(st),
            "source_checkpoint": ckpt_path,
            "experienced_curve": exp_curve.to_serializable(),
            "comparison_vs_fresh": comp.to_serializable(),
            "sub_epoch_points": [pt.to_serializable() for pt in exp_sub_pts],
            "probe_duration_sec": float(exp_probe_sec),
            "sub_epoch_duration_sec": float(exp_sub_sec),
        }

    # 5. Verify all reused source checkpoints remained cryptographically unmodified.
    for st in stage_indices:
        after_sha = sha256_file(provenance.stage_checkpoints[st])
        if after_sha != provenance.stage_sha256[st]:
            raise RuntimeError(
                f"Source checkpoint modified during rep{r_idx} probe{p_idx} H{st}: {after_sha} != {provenance.stage_sha256[st]}"
            )

    block_wall = time.perf_counter() - block_start
    return {
        "status": "completed",
        "replicate_index": int(r_idx),
        "m14_experiment_id": provenance.m14_experiment_id,
        "probe_index": int(p_idx),
        "probe_id": probe_spec.probe_id,
        "probe_metadata": probe_spec.to_metadata_dict(),
        "block_seed": block_seed.to_serializable(),
        "source_checkpoints_verified_unchanged": True,
        "fresh_reference_curve": fresh_curve.to_serializable(),
        "fresh_reference_metrics": fresh_metrics.to_serializable(),
        "fresh_sub_epoch_points": [pt.to_serializable() for pt in fresh_sub_pts],
        "fresh_probe_duration_sec": float(fresh_probe_sec),
        "fresh_sub_epoch_duration_sec": float(fresh_sub_sec),
        "stages": stages_out,
        "block_wall_sec": float(block_wall),
        "peak_rss_mb": float(_peak_rss_mb()),
    }


def compute_m16_statistical_analysis(
    blocks: list[dict[str, Any]],
    *,
    num_replicates: int = 5,
    num_probes: int = M16_NUM_PROBES,
    stage_indices: tuple[int, ...] = M16_STAGE_INDICES,
) -> dict[str, Any]:
    """Compute history-replicate-level primary & secondary paired statistical analyses.

    Hierarchy Safeguard:
        Within each history replicate `r`, the 5 probe gaps are averaged FIRST into a
        single replicate-level scalar (`n = num_replicates`), preventing artificial
        inflation of degrees of freedom from repeated probes.
    """
    completed = [b for b in blocks if b.get("status") == "completed"]
    by_rp: dict[tuple[int, int], dict[str, Any]] = {
        (int(b["replicate_index"]), int(b["probe_index"])): b for b in completed
    }
    reps_present = sorted({int(b["replicate_index"]) for b in completed})
    probes_present = sorted({int(b["probe_index"]) for b in completed})

    metric_extractors: dict[str, Any] = {
        "ep1_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["epoch_1_accuracy_gap_pp"]),
        "final_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["final_accuracy_gap_pp"]),
        "post_start_mean_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["post_start_mean_accuracy_gap_pp"]),
        "auc_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["auc_accuracy_gap_pp"]),
        "initial_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["initial_accuracy_gap_pp"]),
        "learning_gain_gap_pp": lambda c, f, st: float(st["comparison_vs_fresh"]["learning_gain_gap_pp"]),
        "final_loss_gap": lambda c, f, st: float(st["comparison_vs_fresh"]["final_loss_gap"]),
        "auc_loss_gap": lambda c, f, st: float(st["comparison_vs_fresh"]["auc_loss_gap"]),
        "initial_loss_gap": lambda c, f, st: 1.0 * (
            float(st["comparison_vs_fresh"]["experienced"]["initial_loss"])
            - float(st["comparison_vs_fresh"]["fresh_reference"]["initial_loss"])
        ),
        "exp_ep1_acc_pp": lambda c, f, st: 100.0 * float(st["experienced_curve"]["epochs"][1]["test_accuracy"]),
        "fresh_ep1_acc_pp": lambda c, f, st: 100.0 * float(f["epochs"][1]["test_accuracy"]),
        "exp_final_acc_pp": lambda c, f, st: 100.0 * float(st["experienced_curve"]["final_test_accuracy"]),
        "fresh_final_acc_pp": lambda c, f, st: 100.0 * float(f["final_test_accuracy"]),
        "exp_final_loss": lambda c, f, st: float(st["experienced_curve"]["final_test_loss"]),
        "fresh_final_loss": lambda c, f, st: float(f["final_test_loss"]),
        "exp_init_acc_pp": lambda c, f, st: 100.0 * float(st["experienced_curve"]["initial_test_accuracy"]),
        "fresh_init_acc_pp": lambda c, f, st: 100.0 * float(f["initial_test_accuracy"]),
        "exp_init_loss": lambda c, f, st: float(st["experienced_curve"]["initial_test_loss"]),
        "fresh_init_loss": lambda c, f, st: float(f["initial_test_loss"]),
    }

    # History-level replicate means (averaging across the 5 probes within each replicate).
    history_level_series: dict[str, dict[str, list[float]]] = {}
    stage_paired_analyses: dict[str, dict[str, Any]] = {}

    for st_idx in stage_indices:
        st_key = f"H{st_idx}"
        history_level_series[st_key] = {}
        stage_paired_analyses[st_key] = {}
        for idx, (m_name, getter) in enumerate(metric_extractors.items()):
            rep_means: list[float] = []
            for r in reps_present:
                vals = [
                    getter(
                        by_rp[(r, p)],
                        by_rp[(r, p)]["fresh_reference_curve"],
                        by_rp[(r, p)]["stages"][st_key],
                    )
                    for p in probes_present
                    if (r, p) in by_rp
                ]
                rep_means.append(float(np.mean(vals)))
            history_level_series[st_key][m_name] = rep_means

        # Run paired statistics on gap metrics & exp vs fresh accuracy pairs.
        if len(reps_present) >= 2:
            for m_idx, (left_key, right_key, alias) in enumerate(
                [
                    ("exp_ep1_acc_pp", "fresh_ep1_acc_pp", "ep1_gap_pp"),
                    ("exp_final_acc_pp", "fresh_final_acc_pp", "final_gap_pp"),
                    ("exp_init_acc_pp", "fresh_init_acc_pp", "initial_gap_pp"),
                    ("exp_final_loss", "fresh_final_loss", "final_loss_gap"),
                    ("exp_init_loss", "fresh_init_loss", "initial_loss_gap"),
                ]
            ):
                stage_paired_analyses[st_key][alias] = run_confirmatory_paired_analysis(
                    history_level_series[st_key][left_key],
                    history_level_series[st_key][right_key],
                    bootstrap_seed=16800 + st_idx * 20 + m_idx,
                ).to_serializable()

            # Direct zero-tested paired summaries for composite curve gaps (AUC, post_start, gain).
            zeros = [0.0 for _ in reps_present]
            for c_idx, alias in enumerate(
                ("post_start_mean_gap_pp", "auc_gap_pp", "learning_gain_gap_pp", "auc_loss_gap")
            ):
                stage_paired_analyses[st_key][alias] = run_confirmatory_paired_analysis(
                    history_level_series[st_key][alias],
                    zeros,
                    bootstrap_seed=16900 + st_idx * 20 + c_idx,
                ).to_serializable()

    # Cross-stage progression tests on history-replicate means (H4-H0, H9-H4, H9-H0).
    stage_progression: dict[str, Any] = {}
    if len(reps_present) >= 2 and len(stage_indices) >= 2:
        for pair_label, left_st, right_st in (
            ("H4_minus_H0", "H4", "H0"),
            ("H9_minus_H4", "H9", "H4"),
            ("H9_minus_H0", "H9", "H0"),
        ):
            if left_st in history_level_series and right_st in history_level_series:
                stage_progression[pair_label] = {
                    m_name: run_confirmatory_paired_analysis(
                        history_level_series[left_st][m_name],
                        history_level_series[right_st][m_name],
                        bootstrap_seed=16980,
                    ).to_serializable()
                    for m_name in (
                        "ep1_gap_pp",
                        "final_gap_pp",
                        "post_start_mean_gap_pp",
                        "auc_gap_pp",
                        "final_loss_gap",
                    )
                }

    # Probe-level heterogeneity summary (descriptive, n = 5 history replicates per probe).
    probe_heterogeneity: dict[str, Any] = {}
    for p in probes_present:
        p_id = f"probe_{p}"
        probe_heterogeneity[p_id] = {}
        for st_idx in stage_indices:
            st_key = f"H{st_idx}"
            st_dict: dict[str, Any] = {}
            for m_name in ("ep1_gap_pp", "final_gap_pp", "post_start_mean_gap_pp", "auc_gap_pp", "final_loss_gap"):
                vals = [
                    metric_extractors[m_name](
                        by_rp[(r, p)],
                        by_rp[(r, p)]["fresh_reference_curve"],
                        by_rp[(r, p)]["stages"][st_key],
                    )
                    for r in reps_present
                    if (r, p) in by_rp
                ]
                st_dict[m_name] = {
                    "values_by_replicate": vals,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "negative_count": int(sum(1 for v in vals if v < 0.0)),
                }
            probe_heterogeneity[p_id][st_key] = st_dict

    primary_endpoint = None
    if "H9" in stage_paired_analyses and "ep1_gap_pp" in stage_paired_analyses["H9"]:
        primary_endpoint = {
            "name": "H9_mean_over_5_probes_experienced_minus_fresh_epoch1_accuracy_pp",
            "n_history_replicates": len(reps_present),
            "probes_averaged_per_replicate": len(probes_present),
            "replicate_values": history_level_series["H9"]["ep1_gap_pp"],
            "analysis": stage_paired_analyses["H9"]["ep1_gap_pp"],
        }

    return {
        "n_history_replicates": len(reps_present),
        "n_probes": len(probes_present),
        "primary_endpoint": primary_endpoint,
        "history_level_replicate_means": history_level_series,
        "stage_paired_analyses": stage_paired_analyses,
        "stage_progression": stage_progression,
        "probe_heterogeneity": probe_heterogeneity,
    }


def generate_m16_figures(
    *,
    blocks: list[dict[str, Any]],
    stats: dict[str, Any],
    figures_dir: Path,
    stage_indices: tuple[int, ...] = M16_STAGE_INDICES,
) -> dict[str, str]:
    """Generate three deterministic publication-quality diagnostic PNG figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    completed = [b for b in blocks if b.get("status") == "completed"]
    by_rp = {(int(b["replicate_index"]), int(b["probe_index"])): b for b in completed}
    reps = sorted({int(b["replicate_index"]) for b in completed})
    probes = sorted({int(b["probe_index"]) for b in completed})
    epochs = list(range(len(completed[0]["fresh_reference_curve"]["epochs"])))

    out_paths: dict[str, str] = {}

    # Figure 1: Adaptation Trajectories (Accuracy & Loss, Epoch 0..5) across H0, H4, H9
    fig, axes = plt.subplots(2, len(stage_indices), figsize=(15, 8.5), sharex=True)
    if len(stage_indices) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for col, st_idx in enumerate(stage_indices):
        st_key = f"H{st_idx}"
        exp_acc_by_rep: list[list[float]] = []
        fr_acc_by_rep: list[list[float]] = []
        exp_loss_by_rep: list[list[float]] = []
        fr_loss_by_rep: list[list[float]] = []
        for r in reps:
            r_exp_acc = [
                [100.0 * e["test_accuracy"] for e in by_rp[(r, p)]["stages"][st_key]["experienced_curve"]["epochs"]]
                for p in probes if (r, p) in by_rp
            ]
            r_fr_acc = [
                [100.0 * e["test_accuracy"] for e in by_rp[(r, p)]["fresh_reference_curve"]["epochs"]]
                for p in probes if (r, p) in by_rp
            ]
            r_exp_loss = [
                [float(e["test_loss"]) for e in by_rp[(r, p)]["stages"][st_key]["experienced_curve"]["epochs"]]
                for p in probes if (r, p) in by_rp
            ]
            r_fr_loss = [
                [float(e["test_loss"]) for e in by_rp[(r, p)]["fresh_reference_curve"]["epochs"]]
                for p in probes if (r, p) in by_rp
            ]
            exp_acc_by_rep.append(np.mean(r_exp_acc, axis=0).tolist())
            fr_acc_by_rep.append(np.mean(r_fr_acc, axis=0).tolist())
            exp_loss_by_rep.append(np.mean(r_exp_loss, axis=0).tolist())
            fr_loss_by_rep.append(np.mean(r_fr_loss, axis=0).tolist())

        ea_arr = np.asarray(exp_acc_by_rep)
        fa_arr = np.asarray(fr_acc_by_rep)
        el_arr = np.asarray(exp_loss_by_rep)
        fl_arr = np.asarray(fr_loss_by_rep)

        ax_acc = axes[0, col]
        ax_acc.plot(epochs, fa_arr.mean(axis=0), marker="o", label="Fresh Reference", color="#1f77b4", lw=2)
        ax_acc.fill_between(epochs, fa_arr.mean(axis=0) - fa_arr.std(axis=0, ddof=1), fa_arr.mean(axis=0) + fa_arr.std(axis=0, ddof=1), alpha=0.18, color="#1f77b4")
        ax_acc.plot(epochs, ea_arr.mean(axis=0), marker="s", label=f"Experienced ({st_key})", color="#d62728", lw=2)
        ax_acc.fill_between(epochs, ea_arr.mean(axis=0) - ea_arr.std(axis=0, ddof=1), ea_arr.mean(axis=0) + ea_arr.std(axis=0, ddof=1), alpha=0.18, color="#d62728")
        ax_acc.set_title(f"Stage {st_key} — Probe Accuracy (%)")
        ax_acc.set_ylim(0, 101)
        ax_acc.grid(alpha=0.25)
        if col == 0:
            ax_acc.set_ylabel("Test Accuracy (%)")
        ax_acc.legend(loc="lower right", fontsize=9)

        ax_loss = axes[1, col]
        ax_loss.plot(epochs, fl_arr.mean(axis=0), marker="o", label="Fresh Reference", color="#1f77b4", lw=2)
        ax_loss.plot(epochs, el_arr.mean(axis=0), marker="s", label=f"Experienced ({st_key})", color="#d62728", lw=2)
        ax_loss.set_title(f"Stage {st_key} — Probe Cross-Entropy Loss")
        ax_loss.set_yscale("log")
        ax_loss.grid(alpha=0.25)
        ax_loss.set_xlabel("Probe Epoch")
        if col == 0:
            ax_loss.set_ylabel("Test Loss (log scale)")
        ax_loss.legend(loc="upper right", fontsize=9)

    fig.suptitle("M16 Probe Adaptation Trajectories Across 5 Histories × 5 Probes (Mean ± 1 History SD)", fontsize=13)
    fig.tight_layout()
    fig1_path = figures_dir / "fig1_adaptation_trajectories_by_stage.png"
    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    out_paths["fig1_trajectories"] = str(fig1_path)

    # Figure 2: Stage Progression & Primary vs Secondary Paired Gaps
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5))
    stage_x = list(range(len(stage_indices)))
    stage_labels = [f"H{s}" for s in stage_indices]
    for idx, r in enumerate(reps):
        y_vals = [stats["history_level_replicate_means"][sk]["ep1_gap_pp"][idx] for sk in stage_labels]
        ax_l.plot(stage_x, y_vals, marker="o", alpha=0.75, lw=1.6, label=f"Rep {r}")
    mean_ep1 = [float(np.mean(stats["history_level_replicate_means"][sk]["ep1_gap_pp"])) for sk in stage_labels]
    ax_l.plot(stage_x, mean_ep1, marker="D", color="black", lw=2.8, label="Mean (n=5)")
    ax_l.axhline(0.0, color="gray", ls="--", lw=1)
    ax_l.set_xticks(stage_x)
    ax_l.set_xticklabels(stage_labels)
    ax_l.set_ylabel("5-Probe Mean Epoch-1 Gap (Exp - Fresh, pp)")
    ax_l.set_title("History-Replicate Stage Progression (Epoch-1 Gap)")
    ax_l.grid(alpha=0.25)
    ax_l.legend(fontsize=8.5)

    metrics_bar = ["ep1_gap_pp", "post_start_mean_gap_pp", "final_gap_pp"]
    metric_labels = ["Epoch-1 Gap", "Post-Start Mean Gap", "Epoch-5 Final Gap"]
    width = 0.25
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    for m_i, (mk, ml, col) in enumerate(zip(metrics_bar, metric_labels, colors)):
        means = []
        errs = []
        for sk in stage_labels:
            pd = stats["stage_paired_analyses"][sk][mk]["paired_diff"]
            means.append(float(pd["mean"]))
            hw = 0.5 * (float(pd["ci95_upper"]) - float(pd["ci95_lower"]))
            errs.append(hw)
        xs = [x + (m_i - 1) * width for x in stage_x]
        ax_r.bar(xs, means, width=width, yerr=errs, capsize=4, label=ml, color=col, alpha=0.88)
    ax_r.axhline(0.0, color="gray", ls="--", lw=1)
    ax_r.set_xticks(stage_x)
    ax_r.set_xticklabels(stage_labels)
    ax_r.set_ylabel("Mean Paired Gap ± 95% Student-t CI (pp)")
    ax_r.set_title("Mean Paired Gap by Stage & Metric (n=5 Histories)")
    ax_r.grid(axis="y", alpha=0.25)
    ax_r.legend(fontsize=8.5)

    fig.tight_layout()
    fig2_path = figures_dir / "fig2_primary_endpoint_and_stage_progression.png"
    fig.savefig(fig2_path, dpi=200)
    plt.close(fig)
    out_paths["fig2_progression"] = str(fig2_path)

    # Figure 3: Probe Heterogeneity Heatmap (H9 Ep1) + Per-Probe Bars
    if "H9" in stats["stage_paired_analyses"]:
        fig, (ax_hm, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 5))
        mat = np.zeros((len(reps), len(probes)), dtype=np.float64)
        for ri, r in enumerate(reps):
            for pi, p in enumerate(probes):
                mat[ri, pi] = float(by_rp[(r, p)]["stages"]["H9"]["comparison_vs_fresh"]["epoch_1_accuracy_gap_pp"])
        vmax = max(abs(float(np.min(mat))), abs(float(np.max(mat))), 1.0)
        im = ax_hm.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax_hm.set_xticks(range(len(probes)))
        ax_hm.set_xticklabels([f"P{p}" for p in probes])
        ax_hm.set_yticks(range(len(reps)))
        ax_hm.set_yticklabels([f"Rep {r}" for r in reps])
        ax_hm.set_title("H9 Epoch-1 Gap (Exp - Fresh, pp) Heatmap")
        for ri in range(len(reps)):
            for pi in range(len(probes)):
                ax_hm.text(pi, ri, f"{mat[ri, pi]:+.2f}", ha="center", va="center", fontsize=9, color="black")
        fig.colorbar(im, ax=ax_hm, shrink=0.85)

        px = np.arange(len(probes))
        ep1_p_means = [stats["probe_heterogeneity"][f"probe_{p}"]["H9"]["ep1_gap_pp"]["mean"] for p in probes]
        ep1_p_sds = [stats["probe_heterogeneity"][f"probe_{p}"]["H9"]["ep1_gap_pp"]["std"] for p in probes]
        ep5_p_means = [stats["probe_heterogeneity"][f"probe_{p}"]["H9"]["final_gap_pp"]["mean"] for p in probes]
        ep5_p_sds = [stats["probe_heterogeneity"][f"probe_{p}"]["H9"]["final_gap_pp"]["std"] for p in probes]

        ax_bar.bar(px - 0.18, ep1_p_means, width=0.35, yerr=ep1_p_sds, capsize=4, label="H9 Epoch-1 Gap (± SD)", color="#d62728", alpha=0.88)
        ax_bar.bar(px + 0.18, ep5_p_means, width=0.35, yerr=ep5_p_sds, capsize=4, label="H9 Epoch-5 Gap (± SD)", color="#2ca02c", alpha=0.88)
        ax_bar.axhline(0.0, color="gray", ls="--", lw=1)
        ax_bar.set_xticks(px)
        ax_bar.set_xticklabels([f"Probe {p}" for p in probes])
        ax_bar.set_ylabel("Mean Gap Across 5 Histories (pp)")
        ax_bar.set_title("Per-Probe Mean H9 Deficit & Cross-History SD")
        ax_bar.grid(axis="y", alpha=0.25)
        ax_bar.legend(fontsize=9)

        fig.tight_layout()
        fig3_path = figures_dir / "fig3_probe_heterogeneity_heatmap_and_bars.png"
        fig.savefig(fig3_path, dpi=200)
        plt.close(fig)
        out_paths["fig3_heterogeneity"] = str(fig3_path)

    return out_paths


def write_m16_bundle(
    *,
    bundle_dir: Path,
    experiment_id: str,
    git_info: dict[str, Any],
    device_str: str,
    probe_specs: tuple[M16ProbeSpec, ...],
    provenances: tuple[M16HistoryProvenance, ...],
    blocks: list[dict[str, Any]],
    failed_runs: list[dict[str, Any]],
    stats: dict[str, Any],
    figure_paths: dict[str, str],
) -> dict[str, str]:
    """Write all required M16 CSV, JSON, and manifest artifacts from raw data."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    completed = sorted(
        [b for b in blocks if b.get("status") == "completed"],
        key=lambda b: (int(b["replicate_index"]), int(b["probe_index"])),
    )

    csv_paths: dict[str, str] = {}

    # 1. cell_stage_metrics.csv (all 75 replicate x probe x stage cells)
    cell_csv = bundle_dir / "cell_stage_metrics.csv"
    with cell_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicate",
                "m14_experiment_id",
                "probe_index",
                "probe_id",
                "probe_perm_seed",
                "stage",
                "fresh_init_seed",
                "probe_shuffle_seed",
                "exp_init_acc_pp",
                "fresh_init_acc_pp",
                "init_gap_pp",
                "exp_init_loss",
                "fresh_init_loss",
                "exp_ep1_acc_pp",
                "fresh_ep1_acc_pp",
                "ep1_gap_pp",
                "exp_ep5_acc_pp",
                "fresh_ep5_acc_pp",
                "final_gap_pp",
                "post_start_mean_gap_pp",
                "auc_gap_pp",
                "learning_gain_gap_pp",
                "exp_final_loss",
                "fresh_final_loss",
                "final_loss_gap",
                "exp_ep_to_0.95",
                "fresh_ep_to_0.95",
                "exp_ep_to_0.97",
                "fresh_ep_to_0.97",
            ],
        )
        writer.writeheader()
        for blk in completed:
            fr_pts = blk["fresh_reference_curve"]["epochs"]
            fr_m = blk["fresh_reference_metrics"]
            for st_key in sorted(blk["stages"].keys(), key=lambda s: int(s[1:])):
                st_d = blk["stages"][st_key]
                exp_pts = st_d["experienced_curve"]["epochs"]
                comp = st_d["comparison_vs_fresh"]
                exp_m = comp["experienced"]
                writer.writerow(
                    {
                        "replicate": blk["replicate_index"],
                        "m14_experiment_id": blk["m14_experiment_id"],
                        "probe_index": blk["probe_index"],
                        "probe_id": blk["probe_id"],
                        "probe_perm_seed": blk["probe_metadata"]["probe_perm_seed"],
                        "stage": st_key,
                        "fresh_init_seed": blk["block_seed"]["fresh_init_seed"],
                        "probe_shuffle_seed": blk["block_seed"]["probe_shuffle_seed"],
                        "exp_init_acc_pp": f"{100.0 * exp_m['initial_accuracy']:.4f}",
                        "fresh_init_acc_pp": f"{100.0 * fr_m['initial_accuracy']:.4f}",
                        "init_gap_pp": f"{comp['initial_accuracy_gap_pp']:.4f}",
                        "exp_init_loss": f"{exp_m['initial_loss']:.6f}",
                        "fresh_init_loss": f"{fr_m['initial_loss']:.6f}",
                        "exp_ep1_acc_pp": f"{100.0 * float(exp_pts[1]['test_accuracy']):.4f}",
                        "fresh_ep1_acc_pp": f"{100.0 * float(fr_pts[1]['test_accuracy']):.4f}",
                        "ep1_gap_pp": f"{comp['epoch_1_accuracy_gap_pp']:.4f}",
                        "exp_ep5_acc_pp": f"{100.0 * exp_m['final_accuracy']:.4f}",
                        "fresh_ep5_acc_pp": f"{100.0 * fr_m['final_accuracy']:.4f}",
                        "final_gap_pp": f"{comp['final_accuracy_gap_pp']:.4f}",
                        "post_start_mean_gap_pp": f"{comp['post_start_mean_accuracy_gap_pp']:.4f}",
                        "auc_gap_pp": f"{comp['auc_accuracy_gap_pp']:.4f}",
                        "learning_gain_gap_pp": f"{comp['learning_gain_gap_pp']:.4f}",
                        "exp_final_loss": f"{exp_m['final_loss']:.6f}",
                        "fresh_final_loss": f"{fr_m['final_loss']:.6f}",
                        "final_loss_gap": f"{comp['final_loss_gap']:.6f}",
                        "exp_ep_to_0.95": "not_reached" if exp_m["epochs_to_thresholds"].get("0.95") is None else str(exp_m["epochs_to_thresholds"]["0.95"]),
                        "fresh_ep_to_0.95": "not_reached" if fr_m["epochs_to_thresholds"].get("0.95") is None else str(fr_m["epochs_to_thresholds"]["0.95"]),
                        "exp_ep_to_0.97": "not_reached" if exp_m["epochs_to_thresholds"].get("0.97") is None else str(exp_m["epochs_to_thresholds"]["0.97"]),
                        "fresh_ep_to_0.97": "not_reached" if fr_m["epochs_to_thresholds"].get("0.97") is None else str(fr_m["epochs_to_thresholds"]["0.97"]),
                    }
                )
    csv_paths["cell_stage_metrics"] = str(cell_csv)

    # 2. learning_curves.csv
    lc_csv = bundle_dir / "learning_curves.csv"
    with lc_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["replicate", "probe_index", "condition", "epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy"],
        )
        writer.writeheader()
        for blk in completed:
            for pt in blk["fresh_reference_curve"]["epochs"]:
                writer.writerow(
                    {
                        "replicate": blk["replicate_index"],
                        "probe_index": blk["probe_index"],
                        "condition": "fresh_reference",
                        "epoch": pt["epoch"],
                        "train_loss": f"{pt['train_loss']:.8f}",
                        "train_accuracy": f"{pt['train_accuracy']:.8f}",
                        "test_loss": f"{pt['test_loss']:.8f}",
                        "test_accuracy": f"{pt['test_accuracy']:.8f}",
                    }
                )
            for st_key in sorted(blk["stages"].keys(), key=lambda s: int(s[1:])):
                for pt in blk["stages"][st_key]["experienced_curve"]["epochs"]:
                    writer.writerow(
                        {
                            "replicate": blk["replicate_index"],
                            "probe_index": blk["probe_index"],
                            "condition": st_key,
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
            fieldnames=["replicate", "probe_index", "condition", "step", "samples_seen", "test_accuracy", "test_loss"],
        )
        writer.writeheader()
        for blk in completed:
            for pt in blk["fresh_sub_epoch_points"]:
                writer.writerow(
                    {
                        "replicate": blk["replicate_index"],
                        "probe_index": blk["probe_index"],
                        "condition": "fresh_reference",
                        "step": pt["step"],
                        "samples_seen": pt["samples_seen"],
                        "test_accuracy": f"{pt['test_accuracy']:.8f}",
                        "test_loss": f"{pt['test_loss']:.8f}",
                    }
                )
            for st_key in sorted(blk["stages"].keys(), key=lambda s: int(s[1:])):
                for pt in blk["stages"][st_key]["sub_epoch_points"]:
                    writer.writerow(
                        {
                            "replicate": blk["replicate_index"],
                            "probe_index": blk["probe_index"],
                            "condition": st_key,
                            "step": pt["step"],
                            "samples_seen": pt["samples_seen"],
                            "test_accuracy": f"{pt['test_accuracy']:.8f}",
                            "test_loss": f"{pt['test_loss']:.8f}",
                        }
                    )
    csv_paths["sub_epoch_curves"] = str(sub_csv)

    # 4. history_replicate_summaries.csv (n=5 rows per stage)
    hist_csv = bundle_dir / "history_replicate_summaries.csv"
    with hist_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "stage",
                "replicate_idx_order",
                "ep1_gap_pp",
                "final_gap_pp",
                "post_start_mean_gap_pp",
                "auc_gap_pp",
                "initial_gap_pp",
                "learning_gain_gap_pp",
                "final_loss_gap",
            ],
        )
        writer.writeheader()
        reps_sorted = sorted({int(b["replicate_index"]) for b in completed})
        hl = stats.get("history_level_replicate_means", {})
        for st_key in sorted(hl.keys(), key=lambda s: int(s[1:])):
            for i, r in enumerate(reps_sorted):
                writer.writerow(
                    {
                        "stage": st_key,
                        "replicate_idx_order": r,
                        "ep1_gap_pp": f"{hl[st_key]['ep1_gap_pp'][i]:.6f}",
                        "final_gap_pp": f"{hl[st_key]['final_gap_pp'][i]:.6f}",
                        "post_start_mean_gap_pp": f"{hl[st_key]['post_start_mean_gap_pp'][i]:.6f}",
                        "auc_gap_pp": f"{hl[st_key]['auc_gap_pp'][i]:.6f}",
                        "initial_gap_pp": f"{hl[st_key]['initial_gap_pp'][i]:.6f}",
                        "learning_gain_gap_pp": f"{hl[st_key]['learning_gain_gap_pp'][i]:.6f}",
                        "final_loss_gap": f"{hl[st_key]['final_loss_gap'][i]:.6f}",
                    }
                )
    csv_paths["history_replicate_summaries"] = str(hist_csv)

    # 5. runtime_log.csv
    rt_csv = bundle_dir / "runtime_log.csv"
    with rt_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicate",
                "probe_index",
                "fresh_probe_sec",
                "fresh_sub_sec",
                "H0_probe_sec",
                "H4_probe_sec",
                "H9_probe_sec",
                "block_wall_sec",
                "peak_rss_mb",
            ],
        )
        writer.writeheader()
        for blk in completed:
            st = blk["stages"]
            writer.writerow(
                {
                    "replicate": blk["replicate_index"],
                    "probe_index": blk["probe_index"],
                    "fresh_probe_sec": f"{blk['fresh_probe_duration_sec']:.4f}",
                    "fresh_sub_sec": f"{blk['fresh_sub_epoch_duration_sec']:.4f}",
                    "H0_probe_sec": f"{st['H0']['probe_duration_sec']:.4f}" if "H0" in st else "",
                    "H4_probe_sec": f"{st['H4']['probe_duration_sec']:.4f}" if "H4" in st else "",
                    "H9_probe_sec": f"{st['H9']['probe_duration_sec']:.4f}" if "H9" in st else "",
                    "block_wall_sec": f"{blk['block_wall_sec']:.4f}",
                    "peak_rss_mb": f"{blk['peak_rss_mb']:.2f}",
                }
            )
    csv_paths["runtime_log"] = str(rt_csv)

    raw_path = bundle_dir / "raw_metrics.json"
    raw_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_reproducibility": git_info,
                "environment": {
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                    "numpy_version": np.__version__,
                    "matplotlib_version": matplotlib.__version__,
                    "device": device_str,
                    "device_info": get_device_info(),
                },
                "probe_battery": [ps.to_metadata_dict() for ps in probe_specs],
                "history_provenance": [pr.to_serializable() for pr in provenances],
                "blocks": completed,
                "failed_runs": failed_runs,
                "csv_paths": csv_paths,
                "figure_paths": figure_paths,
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
                "num_completed_blocks": len(completed),
                "expected_blocks": len(provenances) * len(probe_specs),
                "num_failed_runs": len(failed_runs),
                "failed_runs": failed_runs,
                "git_reproducibility": git_info,
                "csv_paths": csv_paths,
                "figure_paths": figure_paths,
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
        **figure_paths,
        "raw_metrics": str(raw_path),
        "statistical_analysis": str(stats_path),
        "manifest": str(manifest_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 16 phenomenon validation battery.")
    parser.add_argument("--m14-bundle-dir", type=Path, default=M15_DEFAULT_M14_BUNDLE)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--num-replicates", type=int, default=5)
    parser.add_argument("--num-probes", type=int, default=M16_NUM_PROBES)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed block JSONs in bundle-dir/blocks.")
    parser.add_argument("--analyze-only", action="store_true", help="Recompute stats, CSVs, and figures from saved block JSONs.")
    args = parser.parse_args(argv)

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"milestone_16_{ts_tag}_validation"
    bundle_dir = (
        Path(args.bundle_dir)
        if args.bundle_dir is not None
        else Path(DEFAULT_RESULTS_DIR) / experiment_id
    )
    blocks_dir = bundle_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    failures_path = bundle_dir / "failed_runs.json"

    git_info = get_git_reproducibility_info(PROJECT_ROOT)
    device = resolve_device(args.device)
    provenances = load_m14_history_provenance(
        args.m14_bundle_dir, num_replicates=args.num_replicates
    )
    probe_specs, block_seeds, _ = derive_m16_probe_and_block_plan(
        num_replicates=args.num_replicates,
        num_probes=args.num_probes,
    )

    if not args.analyze_only:
        mnist_bundle = load_mnist(
            MNISTConfig(data_dir=DEFAULT_DATA_DIR, download=False, normalize=True, seed=42)
        )
    else:
        mnist_bundle = None

    print(
        f"[M16] {experiment_id} | bundle={bundle_dir} | git={str(git_info.get('commit_hash') or '')[:12]} clean={git_info.get('working_tree_clean')} | device={device}",
        flush=True,
    )

    failed_runs: list[dict[str, Any]] = []
    if args.resume and failures_path.exists():
        failed_runs = json.loads(failures_path.read_text(encoding="utf-8"))

    completed_blocks: list[dict[str, Any]] = []
    total_blocks = len(provenances) * len(probe_specs)
    done_counter = 0

    for prov in provenances:
        for p_spec in probe_specs:
            done_counter += 1
            block_file = blocks_dir / f"rep{prov.replicate_index}_probe{p_spec.probe_index}.json"
            if (args.resume or args.analyze_only) and block_file.exists():
                loaded = json.loads(block_file.read_text(encoding="utf-8"))
                if loaded.get("status") == "completed":
                    completed_blocks.append(loaded)
                    print(
                        f"[M16] ({done_counter}/{total_blocks}) Loaded cached rep{prov.replicate_index}_probe{p_spec.probe_index}",
                        flush=True,
                    )
                    continue
            if args.analyze_only:
                continue

            print(
                f"[M16] ({done_counter}/{total_blocks}) Running rep{prov.replicate_index} x {p_spec.probe_id} ...",
                flush=True,
            )
            try:
                blk = run_single_m16_block(
                    prov,
                    p_spec,
                    block_seeds[(prov.replicate_index, p_spec.probe_index)],
                    mnist_bundle=mnist_bundle,
                    device=device,
                )
                tmp_file = block_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(blk, indent=2) + "\n", encoding="utf-8")
                tmp_file.replace(block_file)
                completed_blocks.append(blk)

                h9_c = blk["stages"]["H9"]["comparison_vs_fresh"]
                print(
                    f"[M16]   done ({blk['block_wall_sec']:.1f}s, RSS={blk['peak_rss_mb']:.0f}MB) | "
                    f"H9 Ep1 gap={h9_c['epoch_1_accuracy_gap_pp']:+.2f} pp, "
                    f"Ep5 gap={h9_c['final_accuracy_gap_pp']:+.2f} pp",
                    flush=True,
                )
            except Exception as exc:
                err_rec = {
                    "replicate_index": prov.replicate_index,
                    "probe_index": p_spec.probe_index,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                failed_runs.append(err_rec)
                failures_path.write_text(json.dumps(failed_runs, indent=2) + "\n", encoding="utf-8")
                print(f"[M16]   FAILED rep{prov.replicate_index} x {p_spec.probe_id}: {err_rec['error']}", flush=True)

    stats = compute_m16_statistical_analysis(
        completed_blocks,
        num_replicates=args.num_replicates,
        num_probes=args.num_probes,
    )
    figure_paths = (
        generate_m16_figures(
            blocks=completed_blocks,
            stats=stats,
            figures_dir=bundle_dir / "figures",
        )
        if completed_blocks
        else {}
    )
    write_m16_bundle(
        bundle_dir=bundle_dir,
        experiment_id=experiment_id,
        git_info=git_info,
        device_str=str(device),
        probe_specs=probe_specs,
        provenances=provenances,
        blocks=completed_blocks,
        failed_runs=failed_runs,
        stats=stats,
        figure_paths=figure_paths,
    )

    if stats.get("primary_endpoint"):
        pe = stats["primary_endpoint"]["analysis"]
        pd = pe["paired_diff"]
        print(
            f"[M16] PRIMARY ENDPOINT (H9 5-probe mean Ep1 gap): "
            f"{pd['mean']:+.3f} ± {pd['std']:.3f} pp | 95% CI [{pd['ci95_lower']:+.3f}, {pd['ci95_upper']:+.3f}] | "
            f"t={pe['paired_t_statistic']:.2f}, p={pe['paired_t_pvalue']:.4f}, "
            f"sign_flip_p={pe['sign_flip_test']['two_sided_pvalue']:.4f}",
            flush=True,
        )
    return 0 if not failed_runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
