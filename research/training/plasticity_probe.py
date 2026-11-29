"""Loss-of-plasticity (LoP) probing protocol for sequential continual learning.

Evaluates whether accumulated sequential training history alters a model's
ability to learn a fixed, previously unseen probe task compared against a
freshly initialized reference model trained under identical conditions.

This module is strictly observational: it does not modify history training,
implement neuron recycling, or presuppose LoP conclusions.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
import json
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    MAX_SEED,
    get_git_reproducibility_info,
    resolve_device,
    set_seed,
)
from research.training.baseline import (
    DEFAULT_CHECKPOINT_DIR,
    create_optimizer,
    evaluate_model,
    load_model_from_checkpoint,
    train_one_epoch,
    validate_optimizer_name,
)
from research.training.continual import (
    DEFAULT_RESULTS_DIR,
    PROJECT_ROOT,
    SequentialExperimentResult,
    SequentialTrainingConfig,
    StageSummary,
    run_sequential_experiment,
)


@dataclass(frozen=True)
class PlasticityProbeConfig:
    """Configuration for the Milestone 11 history-and-probe protocol."""

    num_history_tasks: int = 5
    history_epochs_per_task: int = 5
    history_seed: int = 42
    history_model_init_seed: int | None = None
    history_perm_seed: int | None = None
    history_data_order_seed: int | None = None
    probe_seed: int = 10042
    probe_shuffle_seed: int | None = None
    probe_epochs: int = 5
    fresh_init_seed: int = 42
    fresh_seed_mode: str = "fixed"  # "fixed" or "per_stage"
    batch_size: int = 64
    test_batch_size: int | None = 256
    learning_rate: float = 0.05
    optimizer_name: str = "sgd"
    hidden_dim: int = 256
    deterministic: bool = True
    device: str = "auto"
    accuracy_thresholds: tuple[float, ...] = (0.90, 0.95, 0.97)
    probe_stage_indices: tuple[int, ...] | None = None
    data_dir: Path | str = DEFAULT_DATA_DIR
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR
    results_dir: Path | str = DEFAULT_RESULTS_DIR

    def __post_init__(self) -> None:
        if (
            isinstance(self.learning_rate, bool)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0.0
        ):
            raise ValueError(
                f"learning_rate must be a finite positive float, got {self.learning_rate!r}."
            )
        for name, val in (
            ("num_history_tasks", self.num_history_tasks),
            ("history_epochs_per_task", self.history_epochs_per_task),
            ("probe_epochs", self.probe_epochs),
            ("batch_size", self.batch_size),
            ("hidden_dim", self.hidden_dim),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")
        if self.test_batch_size is not None and (
            isinstance(self.test_batch_size, bool)
            or not isinstance(self.test_batch_size, int)
            or self.test_batch_size < 1
        ):
            raise ValueError(
                f"test_batch_size must be a positive integer when set, got {self.test_batch_size!r}."
            )
        for seed_name, seed_val in (
            ("history_seed", self.history_seed),
            ("probe_seed", self.probe_seed),
            ("fresh_init_seed", self.fresh_init_seed),
        ):
            if (
                isinstance(seed_val, bool)
                or not isinstance(seed_val, int)
                or not (0 <= seed_val <= MAX_SEED)
            ):
                raise ValueError(
                    f"{seed_name} must be an integer in [0, {MAX_SEED}], got {seed_val!r}."
                )
        for opt_seed_name, opt_seed_val in (
            ("history_model_init_seed", self.history_model_init_seed),
            ("history_perm_seed", self.history_perm_seed),
            ("history_data_order_seed", self.history_data_order_seed),
            ("probe_shuffle_seed", self.probe_shuffle_seed),
        ):
            if opt_seed_val is not None and (
                isinstance(opt_seed_val, bool)
                or not isinstance(opt_seed_val, int)
                or not (0 <= opt_seed_val <= MAX_SEED)
            ):
                raise ValueError(
                    f"{opt_seed_name} must be an integer in [0, {MAX_SEED}], got {opt_seed_val!r}."
                )
        if self.fresh_seed_mode not in ("fixed", "per_stage"):
            raise ValueError(
                f"fresh_seed_mode must be 'fixed' or 'per_stage', got {self.fresh_seed_mode!r}."
            )
        for thr in self.accuracy_thresholds:
            if isinstance(thr, bool) or not np.isfinite(thr) or not (0.0 < thr <= 1.0):
                raise ValueError(
                    f"accuracy_thresholds entries must lie in (0, 1], got {thr!r}."
                )
        if self.probe_stage_indices is not None:
            if not self.probe_stage_indices:
                raise ValueError("probe_stage_indices must not be empty when specified.")
            for st_idx in self.probe_stage_indices:
                if isinstance(st_idx, bool) or not isinstance(st_idx, int) or st_idx < 0:
                    raise ValueError(
                        f"probe_stage_indices entries must be non-negative ints, got {st_idx!r}."
                    )
        validate_optimizer_name(self.optimizer_name)

    @property
    def resolved_test_batch_size(self) -> int:
        return self.batch_size if self.test_batch_size is None else self.test_batch_size

    @property
    def resolved_probe_shuffle_seed(self) -> int:
        return self.probe_seed if self.probe_shuffle_seed is None else self.probe_shuffle_seed

    def fresh_seed_for_stage(self, stage_index: int) -> int:
        if self.fresh_seed_mode == "fixed":
            return self.fresh_init_seed
        return (self.fresh_init_seed + stage_index) % (MAX_SEED + 1)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "num_history_tasks": int(self.num_history_tasks),
            "history_epochs_per_task": int(self.history_epochs_per_task),
            "history_seed": int(self.history_seed),
            "history_model_init_seed": (
                None if self.history_model_init_seed is None else int(self.history_model_init_seed)
            ),
            "history_perm_seed": (
                None if self.history_perm_seed is None else int(self.history_perm_seed)
            ),
            "history_data_order_seed": (
                None if self.history_data_order_seed is None else int(self.history_data_order_seed)
            ),
            "probe_seed": int(self.probe_seed),
            "probe_shuffle_seed": int(self.resolved_probe_shuffle_seed),
            "probe_epochs": int(self.probe_epochs),
            "fresh_init_seed": int(self.fresh_init_seed),
            "fresh_seed_mode": self.fresh_seed_mode,
            "batch_size": int(self.batch_size),
            "test_batch_size": int(self.resolved_test_batch_size),
            "learning_rate": float(self.learning_rate),
            "optimizer_name": validate_optimizer_name(self.optimizer_name),
            "hidden_dim": int(self.hidden_dim),
            "deterministic": bool(self.deterministic),
            "device": str(self.device),
            "accuracy_thresholds": [float(t) for t in self.accuracy_thresholds],
            "probe_stage_indices": (
                None if self.probe_stage_indices is None else [int(i) for i in self.probe_stage_indices]
            ),
            "data_dir": str(self.data_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
            "results_dir": str(self.results_dir),
        }


@dataclass(frozen=True)
class ProbeEpochPoint:
    """Metrics recorded at one probe epoch (including epoch 0 before training)."""

    epoch: int
    train_loss: float
    train_accuracy: float
    train_metric_mode: str
    online_train_loss: float | None
    online_train_accuracy: float | None
    test_loss: float
    test_accuracy: float
    train_duration_sec: float
    eval_duration_sec: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "train_loss": float(self.train_loss),
            "train_accuracy": float(self.train_accuracy),
            "train_metric_mode": self.train_metric_mode,
            "online_train_loss": (
                None if self.online_train_loss is None else float(self.online_train_loss)
            ),
            "online_train_accuracy": (
                None if self.online_train_accuracy is None else float(self.online_train_accuracy)
            ),
            "test_loss": float(self.test_loss),
            "test_accuracy": float(self.test_accuracy),
            "train_duration_sec": float(self.train_duration_sec),
            "eval_duration_sec": float(self.eval_duration_sec),
        }


@dataclass(frozen=True)
class ProbeCurveResult:
    """Full fixed-budget probe learning curve and summary metrics for one condition."""

    condition: str  # "experienced" or "fresh_reference"
    init_seed: int | None
    epochs: tuple[ProbeEpochPoint, ...]
    initial_test_accuracy: float
    initial_test_loss: float
    final_test_accuracy: float
    final_test_loss: float
    initial_train_accuracy: float
    initial_train_loss: float
    final_train_accuracy: float
    final_train_loss: float
    learning_gain: float
    epochs_to_threshold: dict[str, int | None]
    total_train_time_sec: float
    total_eval_time_sec: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "init_seed": None if self.init_seed is None else int(self.init_seed),
            "epochs": [e.to_serializable() for e in self.epochs],
            "initial_test_accuracy": float(self.initial_test_accuracy),
            "initial_test_loss": float(self.initial_test_loss),
            "final_test_accuracy": float(self.final_test_accuracy),
            "final_test_loss": float(self.final_test_loss),
            "initial_train_accuracy": float(self.initial_train_accuracy),
            "initial_train_loss": float(self.initial_train_loss),
            "final_train_accuracy": float(self.final_train_accuracy),
            "final_train_loss": float(self.final_train_loss),
            "learning_gain": float(self.learning_gain),
            "epochs_to_threshold": dict(self.epochs_to_threshold),
            "total_train_time_sec": float(self.total_train_time_sec),
            "total_eval_time_sec": float(self.total_eval_time_sec),
        }


@dataclass(frozen=True)
class StageProbeComparison:
    """Comparison of experienced vs. fresh reference probe curves after one stage."""

    stage_index: int
    history_task_id: str
    history_checkpoint_path: str
    experienced: ProbeCurveResult
    fresh_reference: ProbeCurveResult
    initial_accuracy_gap: float
    final_accuracy_gap: float
    learning_gain_gap: float
    final_loss_gap: float
    probe_duration_sec: float

    @property
    def final_accuracy_gap_pp(self) -> float:
        """Experienced minus fresh final probe test accuracy in percentage points."""
        return 100.0 * self.final_accuracy_gap

    def to_serializable(self) -> dict[str, Any]:
        return {
            "stage_index": int(self.stage_index),
            "history_task_id": self.history_task_id,
            "history_checkpoint_path": self.history_checkpoint_path,
            "experienced": self.experienced.to_serializable(),
            "fresh_reference": self.fresh_reference.to_serializable(),
            "initial_accuracy_gap": float(self.initial_accuracy_gap),
            "final_accuracy_gap": float(self.final_accuracy_gap),
            "final_accuracy_gap_pp": float(self.final_accuracy_gap_pp),
            "learning_gain_gap": float(self.learning_gain_gap),
            "final_loss_gap": float(self.final_loss_gap),
            "probe_duration_sec": float(self.probe_duration_sec),
        }


@dataclass(frozen=True)
class PlasticityProbeExperimentResult:
    """Complete result of the Milestone 11 history-and-probe experiment."""

    experiment_id: str
    history_result: SequentialExperimentResult
    probe_task_metadata: dict[str, Any]
    stage_comparisons: tuple[StageProbeComparison, ...]
    total_probe_time_sec: float
    git_reproducibility: dict[str, Any]
    results_dir: str


def compute_epochs_to_thresholds(
    epoch_points: list[ProbeEpochPoint] | tuple[ProbeEpochPoint, ...],
    thresholds: tuple[float, ...],
) -> dict[str, int | None]:
    """Return earliest probe epoch reaching each predefined accuracy threshold, or ``None``."""
    out: dict[str, int | None] = {}
    for thr in thresholds:
        key = f"{thr:g}"
        reached: int | None = None
        for pt in epoch_points:
            if pt.test_accuracy >= thr:
                reached = int(pt.epoch)
                break
        out[key] = reached
    return out


def train_probe_condition(
    model: nn.Module,
    probe_train_loader: DataLoader[Any],
    probe_test_loader: DataLoader[Any],
    *,
    condition: str,
    init_seed: int | None,
    learning_rate: float,
    probe_epochs: int,
    accuracy_thresholds: tuple[float, ...],
    device: torch.device,
    optimizer_name: str = "sgd",
) -> ProbeCurveResult:
    """Train one isolated probe model for a fixed budget and record its learning curve."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
    )

    points: list[ProbeEpochPoint] = []

    # Epoch 0: baseline evaluation before any probe gradient steps.
    tr0_loss, tr0_acc, tr0_sec, _ = evaluate_model(model, probe_train_loader, criterion, device)
    te0_loss, te0_acc, te0_sec, _ = evaluate_model(model, probe_test_loader, criterion, device)
    points.append(
        ProbeEpochPoint(
            epoch=0,
            train_loss=tr0_loss,
            train_accuracy=tr0_acc,
            train_metric_mode="end_of_epoch_eval",
            online_train_loss=None,
            online_train_accuracy=None,
            test_loss=te0_loss,
            test_accuracy=te0_acc,
            train_duration_sec=0.0,
            eval_duration_sec=tr0_sec + te0_sec,
        )
    )

    for epoch in range(1, probe_epochs + 1):
        online_loss, online_acc, tr_sec, _ = train_one_epoch(
            model, probe_train_loader, criterion, optimizer, device
        )
        tr_loss, tr_acc, tr_eval_sec, _ = evaluate_model(
            model, probe_train_loader, criterion, device
        )
        te_loss, te_acc, te_eval_sec, _ = evaluate_model(
            model, probe_test_loader, criterion, device
        )
        points.append(
            ProbeEpochPoint(
                epoch=epoch,
                train_loss=tr_loss,
                train_accuracy=tr_acc,
                train_metric_mode="end_of_epoch_eval",
                online_train_loss=online_loss,
                online_train_accuracy=online_acc,
                test_loss=te_loss,
                test_accuracy=te_acc,
                train_duration_sec=tr_sec,
                eval_duration_sec=tr_eval_sec + te_eval_sec,
            )
        )

    epoch_tuple = tuple(points)
    init_pt = epoch_tuple[0]
    final_pt = epoch_tuple[-1]
    learning_gain = final_pt.test_accuracy - init_pt.test_accuracy
    thresholds_map = compute_epochs_to_thresholds(epoch_tuple, accuracy_thresholds)

    return ProbeCurveResult(
        condition=condition,
        init_seed=init_seed,
        epochs=epoch_tuple,
        initial_test_accuracy=init_pt.test_accuracy,
        initial_test_loss=init_pt.test_loss,
        final_test_accuracy=final_pt.test_accuracy,
        final_test_loss=final_pt.test_loss,
        initial_train_accuracy=init_pt.train_accuracy,
        initial_train_loss=init_pt.train_loss,
        final_train_accuracy=final_pt.train_accuracy,
        final_train_loss=final_pt.train_loss,
        learning_gain=learning_gain,
        epochs_to_threshold=thresholds_map,
        total_train_time_sec=sum(p.train_duration_sec for p in epoch_tuple),
        total_eval_time_sec=sum(p.eval_duration_sec for p in epoch_tuple),
    )


def _save_probe_curves_csv(
    csv_path: Path,
    experiment_id: str,
    comparisons: list[StageProbeComparison] | tuple[StageProbeComparison, ...],
) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment_id",
        "history_stage",
        "history_task_id",
        "condition",
        "init_seed",
        "probe_epoch",
        "train_loss",
        "train_accuracy",
        "train_metric_mode",
        "online_train_loss",
        "online_train_accuracy",
        "test_loss",
        "test_accuracy",
        "train_duration_sec",
        "eval_duration_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for comp in comparisons:
            for curve in (comp.experienced, comp.fresh_reference):
                for pt in curve.epochs:
                    writer.writerow(
                        {
                            "experiment_id": experiment_id,
                            "history_stage": comp.stage_index,
                            "history_task_id": comp.history_task_id,
                            "condition": curve.condition,
                            "init_seed": "" if curve.init_seed is None else curve.init_seed,
                            "probe_epoch": pt.epoch,
                            "train_loss": f"{pt.train_loss:.8f}",
                            "train_accuracy": f"{pt.train_accuracy:.8f}",
                            "train_metric_mode": pt.train_metric_mode,
                            "online_train_loss": (
                                "" if pt.online_train_loss is None else f"{pt.online_train_loss:.8f}"
                            ),
                            "online_train_accuracy": (
                                "" if pt.online_train_accuracy is None else f"{pt.online_train_accuracy:.8f}"
                            ),
                            "test_loss": f"{pt.test_loss:.8f}",
                            "test_accuracy": f"{pt.test_accuracy:.8f}",
                            "train_duration_sec": f"{pt.train_duration_sec:.6f}",
                            "eval_duration_sec": f"{pt.eval_duration_sec:.6f}",
                        }
                    )
    return csv_path


def _save_stage_comparison_csv(
    csv_path: Path,
    experiment_id: str,
    comparisons: list[StageProbeComparison] | tuple[StageProbeComparison, ...],
    thresholds: tuple[float, ...],
) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    thr_cols = []
    for thr in thresholds:
        key = f"{thr:g}"
        thr_cols.extend([f"exp_epochs_to_{key}", f"fresh_epochs_to_{key}"])

    fieldnames = [
        "experiment_id",
        "history_stage",
        "history_task_id",
        "fresh_init_seed",
        "exp_initial_test_acc",
        "exp_final_test_acc",
        "exp_learning_gain",
        "fresh_initial_test_acc",
        "fresh_final_test_acc",
        "fresh_learning_gain",
        "initial_accuracy_gap",
        "final_accuracy_gap",
        "final_accuracy_gap_pp",
        "learning_gain_gap",
        "final_loss_gap",
        *thr_cols,
        "probe_duration_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for comp in comparisons:
            row: dict[str, Any] = {
                "experiment_id": experiment_id,
                "history_stage": comp.stage_index,
                "history_task_id": comp.history_task_id,
                "fresh_init_seed": comp.fresh_reference.init_seed,
                "exp_initial_test_acc": f"{comp.experienced.initial_test_accuracy:.8f}",
                "exp_final_test_acc": f"{comp.experienced.final_test_accuracy:.8f}",
                "exp_learning_gain": f"{comp.experienced.learning_gain:.8f}",
                "fresh_initial_test_acc": f"{comp.fresh_reference.initial_test_accuracy:.8f}",
                "fresh_final_test_acc": f"{comp.fresh_reference.final_test_accuracy:.8f}",
                "fresh_learning_gain": f"{comp.fresh_reference.learning_gain:.8f}",
                "initial_accuracy_gap": f"{comp.initial_accuracy_gap:.8f}",
                "final_accuracy_gap": f"{comp.final_accuracy_gap:.8f}",
                "final_accuracy_gap_pp": f"{comp.final_accuracy_gap_pp:.4f}",
                "learning_gain_gap": f"{comp.learning_gain_gap:.8f}",
                "final_loss_gap": f"{comp.final_loss_gap:.8f}",
                "probe_duration_sec": f"{comp.probe_duration_sec:.6f}",
            }
            for thr in thresholds:
                key = f"{thr:g}"
                exp_val = comp.experienced.epochs_to_threshold[key]
                fresh_val = comp.fresh_reference.epochs_to_threshold[key]
                row[f"exp_epochs_to_{key}"] = "not_reached" if exp_val is None else exp_val
                row[f"fresh_epochs_to_{key}"] = "not_reached" if fresh_val is None else fresh_val
            writer.writerow(row)
    return csv_path


def _validate_probe_distinct_from_history(
    history_sequence: TaskSequence,
    probe_task: ContinualTask,
) -> None:
    if probe_task.task_id in history_sequence:
        raise ValueError(
            f"probe_task.task_id {probe_task.task_id!r} must not appear in history_sequence."
        )
    hist_types = {
        task.transform_info.get("type")
        for task in history_sequence
        if task.transform_info.get("type") is not None
    }
    probe_type = probe_task.transform_info.get("type")
    if hist_types and probe_type is not None and probe_type not in hist_types:
        raise ValueError(
            f"probe_task transform type {probe_type!r} does not match history transform types {sorted(hist_types)!r}."
        )
    probe_hash = probe_task.transform_info.get("permutation_sha256")
    history_hashes = {
        task.transform_info.get("permutation_sha256") for task in history_sequence
    }
    if probe_hash is not None and probe_hash in history_hashes:
        raise ValueError(
            "probe_task permutation matches one of the history tasks; probe must be distinct."
        )


def run_plasticity_probe_experiment(
    history_sequence: TaskSequence,
    probe_task: ContinualTask,
    config: PlasticityProbeConfig,
    *,
    experiment_prefix: str = "milestone_11",
    repo_dir: Path | str = PROJECT_ROOT,
    verbose: bool = True,
) -> PlasticityProbeExperimentResult:
    """Execute sequential history training with isolated experienced vs. fresh probe runs."""
    _validate_probe_distinct_from_history(history_sequence, probe_task)

    git_info = get_git_reproducibility_info(repo_dir)
    device = resolve_device(config.device)

    train_cfg = SequentialTrainingConfig(
        num_tasks=len(history_sequence),
        epochs_per_task=config.history_epochs_per_task,
        batch_size=config.batch_size,
        test_batch_size=config.resolved_test_batch_size,
        learning_rate=config.learning_rate,
        optimizer_name=config.optimizer_name,
        hidden_dim=config.hidden_dim,
        seed=config.history_seed,
        model_init_seed=config.history_model_init_seed,
        data_order_seed=config.history_data_order_seed,
        deterministic=config.deterministic,
        device=config.device,
        eval_train_end_of_epoch=True,
        data_dir=config.data_dir,
        checkpoint_dir=config.checkpoint_dir,
        results_dir=config.results_dir,
    )

    stage_comparisons: list[StageProbeComparison] = []
    probe_meta = probe_task.to_metadata_dict(include_full_transform=False)

    def _on_stage_complete(stage: StageSummary) -> None:
        if (
            config.probe_stage_indices is not None
            and stage.stage_index not in config.probe_stage_indices
        ):
            return

        stage_probe_start = time.perf_counter()

        # Isolate global RNG state (CPU, Python, NumPy, plus MPS/CUDA if available)
        # so probe runs cannot perturb subsequent history stages.
        py_rng_state = random.getstate()
        np_rng_state = np.random.get_state()
        torch_cpu_rng_state = torch.get_rng_state()
        mps_rng_state = (
            torch.mps.get_rng_state()
            if hasattr(torch, "mps")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch.mps, "get_rng_state")
            else None
        )
        cuda_rng_state = (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )

        try:
            # Build deterministic probe DataLoaders with identical data order for both conditions.
            probe_order_seed = config.resolved_probe_shuffle_seed
            exp_train_loader, exp_test_loader = probe_task.make_dataloaders(
                batch_size=config.batch_size,
                test_batch_size=config.resolved_test_batch_size,
                shuffle_train=True,
                shuffle_test=False,
                seed=probe_order_seed,
            )
            fresh_train_loader, fresh_test_loader = probe_task.make_dataloaders(
                batch_size=config.batch_size,
                test_batch_size=config.resolved_test_batch_size,
                shuffle_train=True,
                shuffle_test=False,
                seed=probe_order_seed,
            )

            # 1) Experienced condition: load isolated copy from saved stage checkpoint.
            exp_model, ckpt_payload = load_model_from_checkpoint(
                stage.checkpoint_path, device=device
            )
            exp_curve = train_probe_condition(
                model=exp_model,
                probe_train_loader=exp_train_loader,
                probe_test_loader=exp_test_loader,
                condition="experienced",
                init_seed=None,
                learning_rate=config.learning_rate,
                probe_epochs=config.probe_epochs,
                accuracy_thresholds=config.accuracy_thresholds,
                device=device,
                optimizer_name=config.optimizer_name,
            )

            # 2) Fresh reference condition: brand-new model initialized deterministically.
            fresh_seed = config.fresh_seed_for_stage(stage.stage_index)
            set_seed(seed=fresh_seed, deterministic=config.deterministic, device=device)
            model_cfg = ckpt_payload["model_config"]
            fresh_model = BaselineMLP(**model_cfg)
            fresh_curve = train_probe_condition(
                model=fresh_model,
                probe_train_loader=fresh_train_loader,
                probe_test_loader=fresh_test_loader,
                condition="fresh_reference",
                init_seed=fresh_seed,
                learning_rate=config.learning_rate,
                probe_epochs=config.probe_epochs,
                accuracy_thresholds=config.accuracy_thresholds,
                device=device,
                optimizer_name=config.optimizer_name,
            )
        finally:
            random.setstate(py_rng_state)
            np.random.set_state(np_rng_state)
            torch.set_rng_state(torch_cpu_rng_state)
            if mps_rng_state is not None and hasattr(torch.mps, "set_rng_state"):
                torch.mps.set_rng_state(mps_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

        probe_duration = time.perf_counter() - stage_probe_start
        comp = StageProbeComparison(
            stage_index=stage.stage_index,
            history_task_id=stage.task_id,
            history_checkpoint_path=stage.checkpoint_path,
            experienced=exp_curve,
            fresh_reference=fresh_curve,
            initial_accuracy_gap=exp_curve.initial_test_accuracy - fresh_curve.initial_test_accuracy,
            final_accuracy_gap=exp_curve.final_test_accuracy - fresh_curve.final_test_accuracy,
            learning_gain_gap=exp_curve.learning_gain - fresh_curve.learning_gain,
            final_loss_gap=exp_curve.final_test_loss - fresh_curve.final_test_loss,
            probe_duration_sec=probe_duration,
        )
        stage_comparisons.append(comp)

        if verbose:
            print(
                f"--- History Stage {stage.stage_index} ({stage.task_id}) | "
                f"hist_acc={stage.current_task_accuracy:.2%} | "
                f"seen_mean={stage.seen_tasks_mean_accuracy:.2%} ---"
            )
            print(
                f"  Experienced Probe : init={exp_curve.initial_test_accuracy:.2%}, "
                f"final={exp_curve.final_test_accuracy:.2%}, "
                f"gain={exp_curve.learning_gain:+.2%}, "
                f"final_loss={exp_curve.final_test_loss:.4f}"
            )
            print(
                f"  Fresh Reference   : init={fresh_curve.initial_test_accuracy:.2%}, "
                f"final={fresh_curve.final_test_accuracy:.2%}, "
                f"gain={fresh_curve.learning_gain:+.2%}, "
                f"final_loss={fresh_curve.final_test_loss:.4f} (seed={fresh_seed})"
            )
            print(
                f"  Comparison Gap    : final_gap={comp.final_accuracy_gap_pp:+.2f} pp, "
                f"gain_gap={100.0 * comp.learning_gain_gap:+.2f} pp, "
                f"probe_time={comp.probe_duration_sec:.2f}s"
            )
            print()

    try:
        history_result = run_sequential_experiment(
            task_sequence=history_sequence,
            config=train_cfg,
            experiment_prefix=experiment_prefix,
            on_stage_complete=_on_stage_complete,
        )
    except Exception as exc:
        # Attach probe partial records if run_sequential_experiment already wrote raw_metrics.json.
        res_root = Path(config.results_dir)
        matching = sorted(
            [p for p in res_root.iterdir() if p.is_dir() and p.name.startswith(f"{experiment_prefix}_")]
        )
        if matching:
            raw_path = matching[-1] / "raw_metrics.json"
            if raw_path.exists():
                payload = json.loads(raw_path.read_text(encoding="utf-8"))
                payload["git_reproducibility"] = git_info
                payload["probe_task_configuration"] = probe_meta
                payload["probe_configuration"] = config.to_serializable()
                payload["partial_stage_probe_comparisons"] = [
                    c.to_serializable() for c in stage_comparisons
                ]
                payload["probe_error"] = repr(exc)
                raw_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raise

    total_probe_time = sum(c.probe_duration_sec for c in stage_comparisons)
    res_dir = Path(history_result.results_dir)

    curves_csv = _save_probe_curves_csv(
        res_dir / "probe_learning_curves.csv",
        history_result.experiment_id,
        stage_comparisons,
    )
    comp_csv = _save_stage_comparison_csv(
        res_dir / "probe_stage_comparison.csv",
        history_result.experiment_id,
        stage_comparisons,
        config.accuracy_thresholds,
    )

    probe_summary_block = {
        "probe_configuration": config.to_serializable(),
        "probe_task_metadata": probe_meta,
        "fresh_reference_protocol": {
            "seed_mode": config.fresh_seed_mode,
            "fresh_init_seed": config.fresh_init_seed,
            "data_order_seed": config.resolved_probe_shuffle_seed,
            "optimizer_name": config.optimizer_name,
            "note": (
                f"At each history stage, a brand-new BaselineMLP and fresh {config.optimizer_name.upper()} "
                "optimizer are initialized from fresh_seed_for_stage(stage) and trained on the "
                "identical probe task and batch order."
            ),
        },
        "total_probe_time_sec": float(total_probe_time),
        "probe_files": {
            "probe_learning_curves_csv": str(curves_csv),
            "probe_stage_comparison_csv": str(comp_csv),
        },
        "stage_comparisons": [c.to_serializable() for c in stage_comparisons],
    }

    for fname in ("raw_metrics.json", "summary.json"):
        fpath = res_dir / fname
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        payload["git_reproducibility"] = git_info
        payload["git_commit"] = git_info["commit_hash"]
        payload["plasticity_probe"] = probe_summary_block
        fpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return PlasticityProbeExperimentResult(
        experiment_id=history_result.experiment_id,
        history_result=history_result,
        probe_task_metadata=probe_meta,
        stage_comparisons=tuple(stage_comparisons),
        total_probe_time_sec=total_probe_time,
        git_reproducibility=git_info,
        results_dir=history_result.results_dir,
    )
