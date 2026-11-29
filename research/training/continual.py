"""Sequential continual learning training, cross-task evaluation, and forgetting analysis.

Implements conventional sequential training across a ``TaskSequence`` without
resetting model parameters between tasks and without any plasticity or
recycling interventions.
"""

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
import torchvision

from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.tasks import ContinualTask, TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    MAX_SEED,
    get_device_info,
    resolve_device,
    set_seed,
)
from research.training.baseline import (
    DEFAULT_CHECKPOINT_DIR,
    create_optimizer,
    evaluate_model,
    train_one_epoch,
    validate_optimizer_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class SequentialTrainingConfig:
    """Configuration for sequential continual learning baseline experiments."""

    num_tasks: int = 5
    epochs_per_task: int = 5
    batch_size: int = 64
    test_batch_size: int | None = 256
    learning_rate: float = 0.05
    optimizer_name: str = "sgd"
    hidden_dim: int = 256
    seed: int = 42
    model_init_seed: int | None = None
    data_order_seed: int | None = None
    deterministic: bool = True
    device: str = "auto"
    eval_train_end_of_epoch: bool = True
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
        for name, value in (
            ("num_tasks", self.num_tasks),
            ("epochs_per_task", self.epochs_per_task),
            ("batch_size", self.batch_size),
            ("hidden_dim", self.hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.test_batch_size is not None and (
            isinstance(self.test_batch_size, bool)
            or not isinstance(self.test_batch_size, int)
            or self.test_batch_size < 1
        ):
            raise ValueError(
                f"test_batch_size must be a positive integer when set, got {self.test_batch_size!r}."
            )
        for seed_name, seed_val in (
            ("seed", self.seed),
            ("model_init_seed", self.model_init_seed),
            ("data_order_seed", self.data_order_seed),
        ):
            if seed_val is not None and (
                isinstance(seed_val, bool)
                or not isinstance(seed_val, int)
                or not (0 <= seed_val <= MAX_SEED)
            ):
                raise ValueError(
                    f"{seed_name} must be an integer in [0, {MAX_SEED}], got {seed_val!r}."
                )
        validate_optimizer_name(self.optimizer_name)

    @property
    def resolved_test_batch_size(self) -> int:
        return self.batch_size if self.test_batch_size is None else self.test_batch_size

    def to_serializable(self) -> dict[str, Any]:
        """Return plain built-in dict safe for JSON and checkpoints."""
        return {
            "num_tasks": int(self.num_tasks),
            "epochs_per_task": int(self.epochs_per_task),
            "batch_size": int(self.batch_size),
            "test_batch_size": int(self.resolved_test_batch_size),
            "learning_rate": float(self.learning_rate),
            "optimizer_name": validate_optimizer_name(self.optimizer_name),
            "hidden_dim": int(self.hidden_dim),
            "seed": int(self.seed),
            "model_init_seed": (
                None if self.model_init_seed is None else int(self.model_init_seed)
            ),
            "data_order_seed": (
                None if self.data_order_seed is None else int(self.data_order_seed)
            ),
            "deterministic": bool(self.deterministic),
            "device": str(self.device),
            "eval_train_end_of_epoch": bool(self.eval_train_end_of_epoch),
            "data_dir": str(self.data_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
            "results_dir": str(self.results_dir),
        }


@dataclass(frozen=True)
class SequentialEpochRecord:
    """Metrics recorded for a single epoch within a sequential task."""

    task_id: str
    task_index: int
    epoch: int
    train_loss: float
    train_accuracy: float
    train_metric_mode: str
    online_train_loss: float
    online_train_accuracy: float
    test_loss: float
    test_accuracy: float
    train_duration_sec: float
    eval_duration_sec: float
    train_samples: int
    test_samples: int

    @property
    def train_samples_per_sec(self) -> float:
        """Training throughput in samples/sec, strictly excluding evaluation."""
        if self.train_duration_sec <= 0.0:
            return 0.0
        return float(self.train_samples) / self.train_duration_sec

    def to_serializable(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_index": int(self.task_index),
            "epoch": int(self.epoch),
            "train_loss": float(self.train_loss),
            "train_accuracy": float(self.train_accuracy),
            "train_metric_mode": self.train_metric_mode,
            "online_train_loss": float(self.online_train_loss),
            "online_train_accuracy": float(self.online_train_accuracy),
            "test_loss": float(self.test_loss),
            "test_accuracy": float(self.test_accuracy),
            "train_duration_sec": float(self.train_duration_sec),
            "eval_duration_sec": float(self.eval_duration_sec),
            "train_samples": int(self.train_samples),
            "test_samples": int(self.test_samples),
            "train_samples_per_sec": float(self.train_samples_per_sec),
        }


@dataclass(frozen=True)
class TaskEvaluationCell:
    """Evaluation of the model after ``stage_index`` on ``eval_task_index`` test set."""

    stage_index: int
    stage_task_id: str
    eval_task_index: int
    eval_task_id: str
    relation: str  # "past", "current", or "future"
    test_loss: float
    test_accuracy: float
    eval_duration_sec: float
    num_samples: int

    def to_serializable(self) -> dict[str, Any]:
        return {
            "stage_index": int(self.stage_index),
            "stage_task_id": self.stage_task_id,
            "eval_task_index": int(self.eval_task_index),
            "eval_task_id": self.eval_task_id,
            "relation": self.relation,
            "test_loss": float(self.test_loss),
            "test_accuracy": float(self.test_accuracy),
            "eval_duration_sec": float(self.eval_duration_sec),
            "num_samples": int(self.num_samples),
        }


@dataclass(frozen=True)
class TaskForgettingMetric:
    """Descriptive forgetting measurement for one task: F_i = max_{k >= i} A_{k,i} - A_{T,i}."""

    task_index: int
    task_id: str
    immediate_accuracy: float
    max_accuracy: float
    max_accuracy_stage: int
    final_accuracy: float
    forgetting: float
    applicable: bool

    def to_serializable(self) -> dict[str, Any]:
        return {
            "task_index": int(self.task_index),
            "task_id": self.task_id,
            "immediate_accuracy": float(self.immediate_accuracy),
            "max_accuracy": float(self.max_accuracy),
            "max_accuracy_stage": int(self.max_accuracy_stage),
            "final_accuracy": float(self.final_accuracy),
            "forgetting": float(self.forgetting),
            "applicable": bool(self.applicable),
        }


@dataclass(frozen=True)
class ForgettingSummary:
    """Per-task and aggregate forgetting metrics computed from ``accuracy_matrix``."""

    formula: str
    per_task: tuple[TaskForgettingMetric, ...]
    mean_forgetting_prior_tasks: float | None

    def to_serializable(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "per_task": [item.to_serializable() for item in self.per_task],
            "mean_forgetting_prior_tasks": (
                None
                if self.mean_forgetting_prior_tasks is None
                else float(self.mean_forgetting_prior_tasks)
            ),
        }


@dataclass(frozen=True)
class StageSummary:
    """End-of-task summary after completing training stage ``stage_index``."""

    stage_index: int
    task_id: str
    epochs: tuple[SequentialEpochRecord, ...]
    evaluations: tuple[TaskEvaluationCell, ...]
    current_task_accuracy: float
    seen_tasks_mean_accuracy: float
    past_tasks_mean_accuracy: float | None
    stage_train_time_sec: float
    stage_eval_time_sec: float
    stage_train_samples_per_sec: float
    checkpoint_path: str

    def to_serializable(self) -> dict[str, Any]:
        return {
            "stage_index": int(self.stage_index),
            "task_id": self.task_id,
            "epochs": [e.to_serializable() for e in self.epochs],
            "evaluations": [ev.to_serializable() for ev in self.evaluations],
            "current_task_accuracy": float(self.current_task_accuracy),
            "seen_tasks_mean_accuracy": float(self.seen_tasks_mean_accuracy),
            "past_tasks_mean_accuracy": (
                None
                if self.past_tasks_mean_accuracy is None
                else float(self.past_tasks_mean_accuracy)
            ),
            "stage_train_time_sec": float(self.stage_train_time_sec),
            "stage_eval_time_sec": float(self.stage_eval_time_sec),
            "stage_train_samples_per_sec": float(self.stage_train_samples_per_sec),
            "checkpoint_path": self.checkpoint_path,
        }


@dataclass(frozen=True)
class SequentialExperimentResult:
    """Complete structured outcome of a sequential continual learning run."""

    experiment_id: str
    timestamp_utc: str
    git_commit: str
    status: str
    device: str
    seed: int
    task_ids: tuple[str, ...]
    stages: tuple[StageSummary, ...]
    accuracy_matrix: list[list[float]]
    loss_matrix: list[list[float]]
    forgetting: ForgettingSummary
    total_train_time_sec: float
    total_eval_time_sec: float
    total_elapsed_time_sec: float
    mean_train_samples_per_sec: float
    checkpoint_paths: tuple[str, ...]
    results_dir: str
    error: str | None = None

    def to_raw_dict(
        self,
        *,
        config: SequentialTrainingConfig,
        model_config: dict[str, int],
        task_sequence_metadata: dict[str, Any],
        environment_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Build complete machine-readable raw record."""
        return {
            "experiment_id": self.experiment_id,
            "timestamp_utc": self.timestamp_utc,
            "git_commit": self.git_commit,
            "status": self.status,
            "error": self.error,
            "seed": int(self.seed),
            "device": self.device,
            "model_config": dict(model_config),
            "training_config": config.to_serializable(),
            "task_sequence_configuration": task_sequence_metadata,
            "environment_information": environment_info,
            "stages": [stage.to_serializable() for stage in self.stages],
            "accuracy_matrix": [list(row) for row in self.accuracy_matrix],
            "loss_matrix": [list(row) for row in self.loss_matrix],
            "forgetting_metrics": self.forgetting.to_serializable(),
            "checkpoint_paths": list(self.checkpoint_paths),
            "timings": {
                "total_train_time_sec": float(self.total_train_time_sec),
                "total_eval_time_sec": float(self.total_eval_time_sec),
                "total_elapsed_time_sec": float(self.total_elapsed_time_sec),
                "mean_train_samples_per_sec": float(self.mean_train_samples_per_sec),
            },
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Build concise summary strictly derived from recorded raw results."""
        final_row = self.accuracy_matrix[-1] if self.accuracy_matrix else []
        final_seen_mean = float(np.mean(final_row)) if final_row else 0.0
        return {
            "experiment_id": self.experiment_id,
            "timestamp_utc": self.timestamp_utc,
            "git_commit": self.git_commit,
            "status": self.status,
            "device": self.device,
            "seed": int(self.seed),
            "task_ids": list(self.task_ids),
            "accuracy_matrix": [list(row) for row in self.accuracy_matrix],
            "loss_matrix": [list(row) for row in self.loss_matrix],
            "final_seen_tasks_mean_accuracy": final_seen_mean,
            "forgetting": self.forgetting.to_serializable(),
            "per_stage_summary": [
                {
                    "stage_index": st.stage_index,
                    "task_id": st.task_id,
                    "current_task_accuracy": st.current_task_accuracy,
                    "seen_tasks_mean_accuracy": st.seen_tasks_mean_accuracy,
                    "past_tasks_mean_accuracy": st.past_tasks_mean_accuracy,
                    "stage_train_time_sec": st.stage_train_time_sec,
                    "stage_eval_time_sec": st.stage_eval_time_sec,
                    "stage_train_samples_per_sec": st.stage_train_samples_per_sec,
                    "checkpoint_path": st.checkpoint_path,
                }
                for st in self.stages
            ],
            "total_train_time_sec": float(self.total_train_time_sec),
            "total_eval_time_sec": float(self.total_eval_time_sec),
            "total_elapsed_time_sec": float(self.total_elapsed_time_sec),
            "mean_train_samples_per_sec": float(self.mean_train_samples_per_sec),
            "checkpoint_paths": list(self.checkpoint_paths),
            "results_dir": self.results_dir,
        }


def compute_forgetting_metrics(
    accuracy_matrix: list[list[float]] | np.ndarray,
    task_ids: tuple[str, ...] | list[str] | None = None,
) -> ForgettingSummary:
    """Compute descriptive forgetting from a ``(T, T)`` task accuracy matrix.

    Definition for task ``i`` after final training stage ``T_final = T - 1``:
        ``F_i = max_{k >= i} A[k, i] - A[T_final, i]``

    For the final task ``i = T - 1``, no subsequent tasks follow it, so
    ``applicable=False`` and ``F_{T-1} = 0.0``.
    """
    mat = np.asarray(accuracy_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
        raise ValueError(
            f"accuracy_matrix must be a non-empty square 2D matrix, got shape {mat.shape}."
        )
    if not np.all(np.isfinite(mat)) or np.any((mat < 0.0) | (mat > 1.0)):
        raise ValueError("accuracy_matrix entries must be finite values in [0, 1].")

    num_tasks = mat.shape[0]
    ids = (
        tuple(task_ids)
        if task_ids is not None
        else tuple(f"task_{i:02d}" for i in range(num_tasks))
    )
    if len(ids) != num_tasks:
        raise ValueError(
            f"task_ids length {len(ids)} does not match matrix size {num_tasks}."
        )

    final_stage = num_tasks - 1
    per_task: list[TaskForgettingMetric] = []
    for i in range(num_tasks):
        post_learn_slice = mat[i:, i]
        rel_max_idx = int(np.argmax(post_learn_slice))
        max_stage = i + rel_max_idx
        max_acc = float(post_learn_slice[rel_max_idx])
        imm_acc = float(mat[i, i])
        fin_acc = float(mat[final_stage, i])
        applicable = i < final_stage
        forgetting = max_acc - fin_acc if applicable else 0.0

        per_task.append(
            TaskForgettingMetric(
                task_index=i,
                task_id=ids[i],
                immediate_accuracy=imm_acc,
                max_accuracy=max_acc,
                max_accuracy_stage=max_stage,
                final_accuracy=fin_acc,
                forgetting=float(forgetting),
                applicable=applicable,
            )
        )

    prior_forgetting = [m.forgetting for m in per_task if m.applicable]
    mean_prior = float(np.mean(prior_forgetting)) if prior_forgetting else None

    return ForgettingSummary(
        formula="F_i = max_{k >= i} A_{k,i} - A_{T,i}",
        per_task=tuple(per_task),
        mean_forgetting_prior_tasks=mean_prior,
    )


def get_git_commit_hash(repo_dir: Path | str = PROJECT_ROOT) -> str:
    """Return the current Git commit hash or a clear unavailable notice."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unavailable (not a git repository or git unavailable)"


def create_unique_experiment_id(
    prefix: str,
    seed: int,
    results_dir: Path | str,
    checkpoint_dir: Path | str,
) -> str:
    """Create a collision-free experiment ID that never overwrites prior runs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_id = f"{prefix}_{stamp}_seed{seed}"
    res_root = Path(results_dir)
    ckpt_root = Path(checkpoint_dir)

    candidate = base_id
    suffix = 1
    while (res_root / candidate).exists() or (ckpt_root / candidate).exists():
        candidate = f"{base_id}_{suffix:02d}"
        suffix += 1
    return candidate


def _collect_environment_info(device_str: str) -> dict[str, Any]:
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "selected_device": device_str,
        "device_info": get_device_info(),
    }


def save_stage_checkpoint(
    checkpoint_path: Path | str,
    model: BaselineMLP,
    config: SequentialTrainingConfig,
    experiment_id: str,
    task: ContinualTask,
    stage_summary: StageSummary,
    git_commit: str,
    timestamp_utc: str,
) -> Path:
    """Persist a portable ``weights_only=True`` checkpoint for a sequential task stage."""
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    cpu_state_dict = {
        key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
    }
    payload = {
        "model_state_dict": cpu_state_dict,
        "model_config": model.get_config(),
        "training_config": config.to_serializable(),
        "experiment_id": str(experiment_id),
        "task_id": str(task.task_id),
        "task_index": int(task.task_index),
        "seed": int(config.seed),
        "metadata": {
            "timestamp_utc": timestamp_utc,
            "git_commit": git_commit,
            "benchmark": task.metadata.get("benchmark", "unknown"),
        },
        "metrics": stage_summary.to_serializable(),
    }
    torch.save(payload, target)
    return target


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_accuracy_matrix_csv(
    path: Path,
    task_ids: tuple[str, ...],
    accuracy_matrix: list[list[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["after_stage_task_id", *task_ids])
        for stage_idx, row in enumerate(accuracy_matrix):
            writer.writerow([task_ids[stage_idx], *(f"{val:.6f}" for val in row)])


def run_sequential_experiment(
    task_sequence: TaskSequence,
    config: SequentialTrainingConfig,
    *,
    model: BaselineMLP | None = None,
    experiment_prefix: str = "milestone_09",
    on_stage_complete: Callable[[StageSummary], None] | None = None,
) -> SequentialExperimentResult:
    """Train a single model sequentially across ``task_sequence`` without resetting.

    Protocol:
        1. Set seeds and initialize a fresh ``BaselineMLP`` (unless supplied for
           controlled testing). Never load a pretrained checkpoint by default.
        2. For each task ``t`` in ``task_sequence``:
           a. Train for ``config.epochs_per_task`` epochs using SGD + CrossEntropyLoss.
           b. Evaluate on every task's test set in ``task_sequence`` (``eval()`` + ``no_grad()``).
           c. Save a stage checkpoint under ``checkpoints/<experiment_id>/``.
        3. Compute descriptive forgetting metrics and write raw JSON, summary
           JSON, and accuracy matrix CSV under ``results/<experiment_id>/``.
    """
    init_seed = config.seed if config.model_init_seed is None else config.model_init_seed
    repro = set_seed(
        seed=init_seed,
        deterministic=config.deterministic,
        device=config.device,
    )
    device = resolve_device(repro.selected_device)

    timestamp_utc = datetime.now(timezone.utc).isoformat()
    git_commit = get_git_commit_hash()
    experiment_id = create_unique_experiment_id(
        prefix=experiment_prefix,
        seed=config.seed,
        results_dir=config.results_dir,
        checkpoint_dir=config.checkpoint_dir,
    )

    run_results_dir = Path(config.results_dir) / experiment_id
    run_ckpt_dir = Path(config.checkpoint_dir) / experiment_id
    run_results_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    first_task = task_sequence[0]
    input_dim = int(np.prod(first_task.image_shape))
    output_dim = int(first_task.num_classes)

    if model is None:
        model = BaselineMLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            output_dim=output_dim,
        )
    model = model.to(device)

    if init_seed != config.seed:
        set_seed(seed=config.seed, deterministic=config.deterministic, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model,
        optimizer_name=config.optimizer_name,
        learning_rate=config.learning_rate,
    )

    # Pre-build DataLoaders for all task test sets once; train loaders use explicit seed.
    base_order_seed = config.seed if config.data_order_seed is None else config.data_order_seed
    task_loaders: list[tuple[Any, Any]] = []
    for task in task_sequence:
        tr_loader, te_loader = task.make_dataloaders(
            batch_size=config.batch_size,
            test_batch_size=config.resolved_test_batch_size,
            shuffle_train=True,
            shuffle_test=False,
            seed=(base_order_seed + task.task_index) % (MAX_SEED + 1),
        )
        task_loaders.append((tr_loader, te_loader))

    env_info = _collect_environment_info(str(device))
    task_seq_meta = task_sequence.to_metadata_dict(include_full_transform=False)

    stages: list[StageSummary] = []
    accuracy_matrix: list[list[float]] = []
    loss_matrix: list[list[float]] = []
    checkpoint_paths: list[str] = []

    overall_start = time.perf_counter()
    try:
        for stage_idx, task in enumerate(task_sequence):
            train_loader, current_test_loader = task_loaders[stage_idx]
            epoch_records: list[SequentialEpochRecord] = []

            for epoch in range(1, config.epochs_per_task + 1):
                online_loss, online_acc, train_sec, train_samples = train_one_epoch(
                    model, train_loader, criterion, optimizer, device
                )

                eval_sec_total = 0.0
                if config.eval_train_end_of_epoch:
                    train_loss, train_acc, tr_eval_sec, _ = evaluate_model(
                        model, train_loader, criterion, device
                    )
                    eval_sec_total += tr_eval_sec
                    metric_mode = "end_of_epoch_eval"
                else:
                    train_loss, train_acc = online_loss, online_acc
                    metric_mode = "online_minibatch_mean"

                test_loss, test_acc, te_eval_sec, test_samples = evaluate_model(
                    model, current_test_loader, criterion, device
                )
                eval_sec_total += te_eval_sec

                epoch_records.append(
                    SequentialEpochRecord(
                        task_id=task.task_id,
                        task_index=task.task_index,
                        epoch=epoch,
                        train_loss=train_loss,
                        train_accuracy=train_acc,
                        train_metric_mode=metric_mode,
                        online_train_loss=online_loss,
                        online_train_accuracy=online_acc,
                        test_loss=test_loss,
                        test_accuracy=test_acc,
                        train_duration_sec=train_sec,
                        eval_duration_sec=eval_sec_total,
                        train_samples=train_samples,
                        test_samples=test_samples,
                    )
                )

            # Cross-task evaluation across every task in the sequence.
            eval_cells: list[TaskEvaluationCell] = []
            acc_row: list[float] = []
            loss_row: list[float] = []
            cross_eval_sec = 0.0

            for eval_idx, eval_task in enumerate(task_sequence):
                _, eval_test_loader = task_loaders[eval_idx]
                ev_loss, ev_acc, ev_sec, ev_samples = evaluate_model(
                    model, eval_test_loader, criterion, device
                )
                cross_eval_sec += ev_sec

                if eval_idx < stage_idx:
                    relation = "past"
                elif eval_idx == stage_idx:
                    relation = "current"
                else:
                    relation = "future"

                eval_cells.append(
                    TaskEvaluationCell(
                        stage_index=stage_idx,
                        stage_task_id=task.task_id,
                        eval_task_index=eval_idx,
                        eval_task_id=eval_task.task_id,
                        relation=relation,
                        test_loss=ev_loss,
                        test_accuracy=ev_acc,
                        eval_duration_sec=ev_sec,
                        num_samples=ev_samples,
                    )
                )
                acc_row.append(ev_acc)
                loss_row.append(ev_loss)

            accuracy_matrix.append(acc_row)
            loss_matrix.append(loss_row)

            seen_accs = acc_row[: stage_idx + 1]
            past_accs = acc_row[:stage_idx]
            stage_train_sec = sum(r.train_duration_sec for r in epoch_records)
            stage_eval_sec = sum(r.eval_duration_sec for r in epoch_records) + cross_eval_sec
            stage_train_samples = sum(r.train_samples for r in epoch_records)
            stage_throughput = (
                float(stage_train_samples) / stage_train_sec
                if stage_train_sec > 0.0
                else 0.0
            )

            ckpt_file = run_ckpt_dir / f"task_{stage_idx:02d}_{task.task_id}.pt"
            # Build provisional StageSummary to embed in checkpoint, then store final path.
            stage_summary = StageSummary(
                stage_index=stage_idx,
                task_id=task.task_id,
                epochs=tuple(epoch_records),
                evaluations=tuple(eval_cells),
                current_task_accuracy=acc_row[stage_idx],
                seen_tasks_mean_accuracy=float(np.mean(seen_accs)),
                past_tasks_mean_accuracy=(
                    float(np.mean(past_accs)) if past_accs else None
                ),
                stage_train_time_sec=stage_train_sec,
                stage_eval_time_sec=stage_eval_sec,
                stage_train_samples_per_sec=stage_throughput,
                checkpoint_path=str(ckpt_file),
            )
            save_stage_checkpoint(
                checkpoint_path=ckpt_file,
                model=model,
                config=config,
                experiment_id=experiment_id,
                task=task,
                stage_summary=stage_summary,
                git_commit=git_commit,
                timestamp_utc=timestamp_utc,
            )

            stages.append(stage_summary)
            checkpoint_paths.append(str(ckpt_file))
            if on_stage_complete is not None:
                on_stage_complete(stage_summary)

        total_elapsed_sec = time.perf_counter() - overall_start
        total_train_sec = sum(s.stage_train_time_sec for s in stages)
        total_eval_sec = sum(s.stage_eval_time_sec for s in stages)
        total_train_samples = sum(
            ep.train_samples for s in stages for ep in s.epochs
        )
        mean_throughput = (
            float(total_train_samples) / total_train_sec
            if total_train_sec > 0.0
            else 0.0
        )

        forgetting = compute_forgetting_metrics(
            accuracy_matrix=accuracy_matrix,
            task_ids=task_sequence.task_ids,
        )

        result = SequentialExperimentResult(
            experiment_id=experiment_id,
            timestamp_utc=timestamp_utc,
            git_commit=git_commit,
            status="completed",
            device=str(device),
            seed=config.seed,
            task_ids=task_sequence.task_ids,
            stages=tuple(stages),
            accuracy_matrix=accuracy_matrix,
            loss_matrix=loss_matrix,
            forgetting=forgetting,
            total_train_time_sec=total_train_sec,
            total_eval_time_sec=total_eval_sec,
            total_elapsed_time_sec=total_elapsed_sec,
            mean_train_samples_per_sec=mean_throughput,
            checkpoint_paths=tuple(checkpoint_paths),
            results_dir=str(run_results_dir),
            error=None,
        )

        _write_json(
            run_results_dir / "raw_metrics.json",
            result.to_raw_dict(
                config=config,
                model_config=model.get_config(),
                task_sequence_metadata=task_seq_meta,
                environment_info=env_info,
            ),
        )
        _write_json(run_results_dir / "summary.json", result.to_summary_dict())
        _write_accuracy_matrix_csv(
            run_results_dir / "accuracy_matrix.csv",
            task_sequence.task_ids,
            accuracy_matrix,
        )
        return result

    except Exception as exc:
        failed_elapsed = time.perf_counter() - overall_start
        partial_payload = {
            "experiment_id": experiment_id,
            "timestamp_utc": timestamp_utc,
            "git_commit": git_commit,
            "status": "failed",
            "error": repr(exc),
            "seed": int(config.seed),
            "device": str(device),
            "model_config": model.get_config(),
            "training_config": config.to_serializable(),
            "task_sequence_configuration": task_seq_meta,
            "environment_information": env_info,
            "completed_stages": [s.to_serializable() for s in stages],
            "partial_accuracy_matrix": accuracy_matrix,
            "partial_loss_matrix": loss_matrix,
            "checkpoint_paths": checkpoint_paths,
            "elapsed_before_failure_sec": float(failed_elapsed),
        }
        _write_json(run_results_dir / "raw_metrics.json", partial_payload)
        raise
