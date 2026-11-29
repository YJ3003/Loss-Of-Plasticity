"""Observational hidden-layer neuron activity diagnostics for sequential learning.

Collects hidden ReLU activations on fixed, deterministic diagnostic test subsets
without modifying model parameters, gradients, optimizer state, or training
behavior. All metrics are strictly descriptive and observational.
"""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from research.reproducibility import MAX_SEED, synchronize_device
from src.neuron_analysis import (
    compute_cosine_similarity_matrix,
    compute_pearson_correlation_matrix,
)


@dataclass(frozen=True)
class DiagnosticConfig:
    """Configuration for observational neuron activity diagnostics."""

    sample_size: int = 1000
    sampling_seed: int = 42
    dormancy_threshold: float = 0.01
    batch_size: int = 256
    save_activation_matrices: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.sample_size, bool) or not isinstance(self.sample_size, int) or self.sample_size < 1:
            raise ValueError(f"sample_size must be a positive integer, got {self.sample_size!r}.")
        if (
            isinstance(self.sampling_seed, bool)
            or not isinstance(self.sampling_seed, int)
            or not (0 <= self.sampling_seed <= MAX_SEED)
        ):
            raise ValueError(
                f"sampling_seed must be an integer in [0, {MAX_SEED}], got {self.sampling_seed!r}."
            )
        if (
            isinstance(self.dormancy_threshold, bool)
            or not np.isfinite(self.dormancy_threshold)
            or not (0.0 <= self.dormancy_threshold <= 1.0)
        ):
            raise ValueError(
                f"dormancy_threshold must lie in [0.0, 1.0], got {self.dormancy_threshold!r}."
            )
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}.")

    def to_serializable(self) -> dict[str, Any]:
        return {
            "sample_size": int(self.sample_size),
            "sampling_seed": int(self.sampling_seed),
            "sampling_method": "seeded_uniform_without_replacement_sorted",
            "dormancy_threshold": float(self.dormancy_threshold),
            "dormancy_criterion": "activation_rate <= dormancy_threshold (operational)",
            "batch_size": int(self.batch_size),
            "save_activation_matrices": bool(self.save_activation_matrices),
        }


@dataclass(frozen=True)
class NeuronMetricRecord:
    """Descriptive activity metrics for a single hidden neuron."""

    neuron_index: int
    mean_activation: float
    std_activation: float
    activation_rate: float
    is_dormant: bool
    nonzero_count: int
    min_activation: float
    median_activation: float
    max_activation: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "neuron_index": int(self.neuron_index),
            "mean_activation": float(self.mean_activation),
            "std_activation": float(self.std_activation),
            "activation_rate": float(self.activation_rate),
            "is_dormant": bool(self.is_dormant),
            "nonzero_count": int(self.nonzero_count),
            "min_activation": float(self.min_activation),
            "median_activation": float(self.median_activation),
            "max_activation": float(self.max_activation),
        }


@dataclass(frozen=True)
class LayerAggregateStats:
    """Layer-level aggregate summary across all hidden neurons."""

    num_hidden_neurons: int
    num_samples: int
    dormancy_threshold: float
    dormant_neuron_count: int
    dormant_neuron_percentage: float
    mean_activation_rate: float
    median_activation_rate: float
    mean_neuron_activation: float
    activation_rate_distribution: dict[str, Any]
    mean_activation_distribution: dict[str, float]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "num_hidden_neurons": int(self.num_hidden_neurons),
            "num_samples": int(self.num_samples),
            "dormancy_threshold": float(self.dormancy_threshold),
            "dormant_neuron_count": int(self.dormant_neuron_count),
            "dormant_neuron_percentage": float(self.dormant_neuron_percentage),
            "mean_activation_rate": float(self.mean_activation_rate),
            "median_activation_rate": float(self.median_activation_rate),
            "mean_neuron_activation": float(self.mean_neuron_activation),
            "activation_rate_distribution": dict(self.activation_rate_distribution),
            "mean_activation_distribution": dict(self.mean_activation_distribution),
        }


@dataclass(frozen=True)
class StageTaskDiagnostics:
    """Complete neuron- and layer-level diagnostics for one (stage, eval_task) pair."""

    experiment_id: str
    training_stage: int
    stage_task_id: str
    eval_task_index: int
    eval_task_id: str
    eval_relation: str
    diagnostic_duration_sec: float
    sample_indices: tuple[int, ...]
    layer_stats: LayerAggregateStats
    per_neuron: tuple[NeuronMetricRecord, ...]
    activation_matrix_path: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "training_stage": int(self.training_stage),
            "stage_task_id": self.stage_task_id,
            "eval_task_index": int(self.eval_task_index),
            "eval_task_id": self.eval_task_id,
            "eval_relation": self.eval_relation,
            "diagnostic_duration_sec": float(self.diagnostic_duration_sec),
            "num_samples": len(self.sample_indices),
            "layer_stats": self.layer_stats.to_serializable(),
            "activation_matrix_path": self.activation_matrix_path,
        }


def sample_diagnostic_indices(
    dataset_size: int,
    sample_size: int,
    seed: int,
    task_index: int,
) -> np.ndarray:
    """Deterministically sample sorted unique indices from ``[0, dataset_size)``."""
    if isinstance(dataset_size, bool) or dataset_size < 1:
        raise ValueError(f"dataset_size must be >= 1, got {dataset_size!r}.")
    if isinstance(sample_size, bool) or sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= MAX_SEED):
        raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}.")
    if isinstance(task_index, bool) or task_index < 0:
        raise ValueError(f"task_index must be >= 0, got {task_index!r}.")

    eff_count = min(int(sample_size), int(dataset_size))
    rng = np.random.default_rng(np.random.SeedSequence([seed, task_index]))
    chosen = rng.choice(dataset_size, size=eff_count, replace=False)
    return np.sort(chosen.astype(np.int64))


def collect_hidden_activations(
    model: nn.Module,
    data_loader: DataLoader[Any],
    device: torch.device,
    *,
    layer_attr: str = "activation",
) -> tuple[np.ndarray, float]:
    """Collect hidden-layer activations via forward hook without modifying model state.

    Labels yielded by ``data_loader`` are ignored. The model is temporarily placed
    in ``eval()`` mode under ``torch.no_grad()`` and restored to its original
    ``training`` flag afterwards.
    """
    if not hasattr(model, layer_attr):
        raise AttributeError(
            f"Model {type(model).__name__} does not expose hidden layer attribute {layer_attr!r}."
        )
    target_layer = getattr(model, layer_attr)
    if not isinstance(target_layer, nn.Module):
        raise TypeError(
            f"Attribute {layer_attr!r} must be an nn.Module, got {type(target_layer).__name__}."
        )

    captured_batches: list[torch.Tensor] = []

    def _hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured_batches.append(output.detach().cpu())

    was_training = model.training
    handle = target_layer.register_forward_hook(_hook)

    try:
        model.eval()
        synchronize_device(device)
        start_time = time.perf_counter()

        with torch.no_grad():
            for batch in data_loader:
                images = batch[0] if isinstance(batch, (tuple, list)) else batch
                images = images.to(device)
                _ = model(images)

        synchronize_device(device)
        duration_sec = time.perf_counter() - start_time
    finally:
        handle.remove()
        model.train(was_training)

    if not captured_batches:
        raise ValueError("data_loader produced 0 batches during activation collection.")

    activations = torch.cat(captured_batches, dim=0).numpy()
    if activations.ndim != 2 or activations.shape[0] == 0 or activations.shape[1] == 0:
        raise ValueError(
            f"Expected 2D hidden activation matrix, got shape {activations.shape}."
        )
    return activations, float(duration_sec)


def _validate_activation_matrix(activations: np.ndarray | list[list[float]]) -> np.ndarray:
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D activation matrix (num_samples, num_hidden_neurons), "
            f"got {arr.ndim}D with shape {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Activation matrix must be non-empty, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Activation matrix must contain only finite values.")
    return arr


def _summarize_distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
        "std": float(np.std(values, ddof=0)),
    }


def compute_neuron_diagnostics(
    activations: np.ndarray | list[list[float]],
    dormancy_threshold: float = 0.01,
) -> tuple[tuple[NeuronMetricRecord, ...], LayerAggregateStats]:
    """Compute per-neuron and layer-level descriptive metrics from ``(N, H)`` activations."""
    if (
        isinstance(dormancy_threshold, bool)
        or not np.isfinite(dormancy_threshold)
        or not (0.0 <= dormancy_threshold <= 1.0)
    ):
        raise ValueError(
            f"dormancy_threshold must lie in [0.0, 1.0], got {dormancy_threshold!r}."
        )

    A = _validate_activation_matrix(activations)
    num_samples, num_neurons = A.shape

    means = np.mean(A, axis=0)
    stds = np.std(A, axis=0, ddof=0)
    stds[np.ptp(A, axis=0) == 0.0] = 0.0

    mins = np.min(A, axis=0)
    medians = np.median(A, axis=0)
    maxs = np.max(A, axis=0)

    positive_mask = A > 0.0
    nonzero_counts = np.sum(positive_mask, axis=0, dtype=np.int64)
    activation_rates = nonzero_counts.astype(np.float64) / float(num_samples)
    dormant_mask = activation_rates <= float(dormancy_threshold)

    per_neuron = tuple(
        NeuronMetricRecord(
            neuron_index=idx,
            mean_activation=float(means[idx]),
            std_activation=float(stds[idx]),
            activation_rate=float(activation_rates[idx]),
            is_dormant=bool(dormant_mask[idx]),
            nonzero_count=int(nonzero_counts[idx]),
            min_activation=float(mins[idx]),
            median_activation=float(medians[idx]),
            max_activation=float(maxs[idx]),
        )
        for idx in range(num_neurons)
    )

    dormant_count = int(np.sum(dormant_mask))
    dormant_pct = 100.0 * float(dormant_count) / float(num_neurons)

    # Coarse interpretable bins for activation rates in [0, 1].
    rate_bins = {
        "eq_0": int(np.sum(activation_rates == 0.0)),
        "le_threshold": dormant_count,
        "gt_threshold_to_0.10": int(
            np.sum((activation_rates > dormancy_threshold) & (activation_rates <= 0.10))
        ),
        "0.10_to_0.50": int(
            np.sum((activation_rates > 0.10) & (activation_rates <= 0.50))
        ),
        "0.50_to_1.00": int(np.sum(activation_rates > 0.50)),
    }
    rate_dist = {
        **_summarize_distribution(activation_rates),
        "bins": rate_bins,
    }
    mean_dist = _summarize_distribution(means)

    layer_stats = LayerAggregateStats(
        num_hidden_neurons=num_neurons,
        num_samples=num_samples,
        dormancy_threshold=float(dormancy_threshold),
        dormant_neuron_count=dormant_count,
        dormant_neuron_percentage=float(dormant_pct),
        mean_activation_rate=float(np.mean(activation_rates)),
        median_activation_rate=float(np.median(activation_rates)),
        mean_neuron_activation=float(np.mean(means)),
        activation_rate_distribution=rate_dist,
        mean_activation_distribution=mean_dist,
    )
    return per_neuron, layer_stats


def evaluate_model_diagnostics_on_dataset(
    model: nn.Module,
    dataset: Dataset[Any],
    *,
    sample_indices: np.ndarray,
    device: torch.device,
    config: DiagnosticConfig,
    experiment_id: str,
    training_stage: int,
    stage_task_id: str,
    eval_task_index: int,
    eval_task_id: str,
    eval_relation: str,
    activation_output_path: Path | None = None,
) -> StageTaskDiagnostics:
    """Evaluate hidden-layer diagnostics on a deterministic subset of ``dataset``."""
    subset = Subset(dataset, sample_indices.tolist())
    loader = DataLoader(subset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    activations, duration_sec = collect_hidden_activations(model, loader, device)
    per_neuron, layer_stats = compute_neuron_diagnostics(
        activations, dormancy_threshold=config.dormancy_threshold
    )

    saved_act_path: str | None = None
    if config.save_activation_matrices and activation_output_path is not None:
        activation_output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            activation_output_path,
            activations=activations.astype(np.float32),
            sample_indices=sample_indices.astype(np.int64),
        )
        saved_act_path = str(activation_output_path)

    return StageTaskDiagnostics(
        experiment_id=experiment_id,
        training_stage=training_stage,
        stage_task_id=stage_task_id,
        eval_task_index=eval_task_index,
        eval_task_id=eval_task_id,
        eval_relation=eval_relation,
        diagnostic_duration_sec=duration_sec,
        sample_indices=tuple(int(i) for i in sample_indices.tolist()),
        layer_stats=layer_stats,
        per_neuron=per_neuron,
        activation_matrix_path=saved_act_path,
    )


def save_diagnostics_csv(
    csv_path: Path | str,
    diagnostics_records: list[StageTaskDiagnostics] | tuple[StageTaskDiagnostics, ...],
) -> Path:
    """Write flattened per-neuron diagnostic records to a structured CSV table."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_id",
        "training_stage",
        "stage_task_id",
        "eval_task_index",
        "eval_task_id",
        "eval_relation",
        "neuron_index",
        "mean_activation",
        "std_activation",
        "activation_rate",
        "is_dormant",
        "nonzero_count",
        "min_activation",
        "median_activation",
        "max_activation",
    ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for diag in diagnostics_records:
            for neuron in diag.per_neuron:
                writer.writerow(
                    {
                        "experiment_id": diag.experiment_id,
                        "training_stage": diag.training_stage,
                        "stage_task_id": diag.stage_task_id,
                        "eval_task_index": diag.eval_task_index,
                        "eval_task_id": diag.eval_task_id,
                        "eval_relation": diag.eval_relation,
                        "neuron_index": neuron.neuron_index,
                        "mean_activation": f"{neuron.mean_activation:.8f}",
                        "std_activation": f"{neuron.std_activation:.8f}",
                        "activation_rate": f"{neuron.activation_rate:.8f}",
                        "is_dormant": int(neuron.is_dormant),
                        "nonzero_count": neuron.nonzero_count,
                        "min_activation": f"{neuron.min_activation:.8f}",
                        "median_activation": f"{neuron.median_activation:.8f}",
                        "max_activation": f"{neuron.max_activation:.8f}",
                    }
                )
    return target


def save_diagnostics_summary_json(
    json_path: Path | str,
    *,
    experiment_id: str,
    config: DiagnosticConfig,
    sampling_metadata: dict[str, Any],
    diagnostics_records: list[StageTaskDiagnostics] | tuple[StageTaskDiagnostics, ...],
    total_diagnostic_time_sec: float,
) -> Path:
    """Write layer-level diagnostic summaries, metric definitions, and sampling metadata."""
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment_id": experiment_id,
        "diagnostic_config": config.to_serializable(),
        "metric_definitions": {
            "mean_activation": "(1 / N) * sum_{n=1..N} A[n, j]",
            "std_activation": "sqrt((1 / N) * sum_{n=1..N} (A[n, j] - mean_j)^2)  [population std, ddof=0]",
            "activation_rate": "(1 / N) * sum_{n=1..N} 1[A[n, j] > 0]",
            "is_dormant": "1[activation_rate <= dormancy_threshold]  [operational criterion only]",
            "nonzero_count": "sum_{n=1..N} 1[A[n, j] > 0]",
            "min_median_max_activation": "min, median, and max of A[:, j] over N samples",
            "activation_matrix_schema": {
                "format": "compressed NumPy .npz with keys 'activations' and 'sample_indices'",
                "activations_shape": "[num_samples, num_hidden_neurons]",
                "activations_dtype": "float32",
                "sample_indices_shape": "[num_samples]",
                "sample_indices_dtype": "int64",
                "row_mapping": "row n corresponds to task.test_dataset[sample_indices[n]]",
                "col_mapping": "column h corresponds to hidden neuron index h (0-based)",
            },
        },
        "sampling_metadata": sampling_metadata,
        "total_diagnostic_time_sec": float(total_diagnostic_time_sec),
        "stage_task_summaries": [diag.to_summary_dict() for diag in diagnostics_records],
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


@dataclass(frozen=True)
class ParameterAndSimilarityDiagnostics:
    """Read-only parameter norm, multi-threshold dormancy, and similarity summary."""

    num_hidden_neurons: int
    dormancy_by_threshold: dict[str, dict[str, float | int]]
    input_weight_norm_stats: dict[str, float]
    output_weight_norm_stats: dict[str, float]
    bias_stats: dict[str, float]
    cosine_similarity_summary: dict[str, float | int | None]
    pearson_correlation_summary: dict[str, float | int | None]
    activation_effective_rank: float
    zero_norm_neuron_count: int
    constant_neuron_count: int

    def to_serializable(self) -> dict[str, Any]:
        return {
            "num_hidden_neurons": int(self.num_hidden_neurons),
            "dormancy_by_threshold": dict(self.dormancy_by_threshold),
            "input_weight_norm_stats": dict(self.input_weight_norm_stats),
            "output_weight_norm_stats": dict(self.output_weight_norm_stats),
            "bias_stats": dict(self.bias_stats),
            "cosine_similarity_summary": dict(self.cosine_similarity_summary),
            "pearson_correlation_summary": dict(self.pearson_correlation_summary),
            "activation_effective_rank": float(self.activation_effective_rank),
            "zero_norm_neuron_count": int(self.zero_norm_neuron_count),
            "constant_neuron_count": int(self.constant_neuron_count),
        }


def _summarize_offdiag_similarity(
    matrix: np.ndarray,
    *,
    high_threshold: float,
) -> dict[str, float | int | None]:
    h = int(matrix.shape[0])
    tri_r, tri_c = np.triu_indices(h, k=1)
    vals = matrix[tri_r, tri_c]
    valid_mask = np.isfinite(vals)
    valid = vals[valid_mask]
    total_pairs = int(vals.size)
    valid_pairs = int(valid.size)
    nan_pairs = total_pairs - valid_pairs
    if valid_pairs == 0:
        return {
            "total_pairs": total_pairs,
            "valid_pairs": 0,
            "nan_pairs": nan_pairs,
            "mean": None,
            "mean_abs": None,
            "median_abs": None,
            "p90_abs": None,
            f"frac_abs_gt_{high_threshold:g}": None,
        }
    abs_vals = np.abs(valid)
    return {
        "total_pairs": total_pairs,
        "valid_pairs": valid_pairs,
        "nan_pairs": nan_pairs,
        "mean": float(np.mean(valid)),
        "mean_abs": float(np.mean(abs_vals)),
        "median_abs": float(np.median(abs_vals)),
        "p90_abs": float(np.percentile(abs_vals, 90)),
        f"frac_abs_gt_{high_threshold:g}": float(np.mean(abs_vals > high_threshold)),
    }


def _compute_activation_effective_rank(A: np.ndarray) -> float:
    centered = A - np.mean(A, axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    energy = sv ** 2
    total = float(np.sum(energy))
    if total <= 0.0:
        return 0.0
    probs = energy[energy > 0.0] / total
    entropy = float(-np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def compute_parameter_and_similarity_diagnostics(
    model: nn.Module,
    activations: np.ndarray | list[list[float]],
    *,
    dormancy_thresholds: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05),
) -> ParameterAndSimilarityDiagnostics:
    """Inspect hidden weights/biases (``fc1``, ``fc2``) and pairwise activation geometry.

    Strictly read-only: never modifies weights or triggers gradient computation.
    """
    A = _validate_activation_matrix(activations)
    num_samples, num_neurons = A.shape
    if not hasattr(model, "fc1") or not hasattr(model, "fc2"):
        raise AttributeError("Model must expose 'fc1' and 'fc2' layers for weight diagnostics.")

    fc1 = getattr(model, "fc1")
    fc2 = getattr(model, "fc2")
    with torch.no_grad():
        w1 = fc1.weight.detach().cpu().to(dtype=torch.float64).numpy()
        b1 = (
            fc1.bias.detach().cpu().to(dtype=torch.float64).numpy()
            if fc1.bias is not None
            else np.zeros(num_neurons, dtype=np.float64)
        )
        w2 = fc2.weight.detach().cpu().to(dtype=torch.float64).numpy()

    if w1.shape[0] != num_neurons or w2.shape[1] != num_neurons:
        raise ValueError(
            f"Weight shapes w1={w1.shape}, w2={w2.shape} do not match hidden width {num_neurons}."
        )

    in_norms = np.linalg.norm(w1, axis=1)
    out_norms = np.linalg.norm(w2, axis=0)

    activation_rates = np.sum(A > 0.0, axis=0, dtype=np.float64) / float(num_samples)
    dormancy_map: dict[str, dict[str, float | int]] = {}
    for thr in dormancy_thresholds:
        if isinstance(thr, bool) or not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError(f"dormancy threshold must lie in [0, 1], got {thr!r}.")
        cnt = int(np.sum(activation_rates <= float(thr)))
        dormancy_map[f"{thr:g}"] = {
            "dormant_count": cnt,
            "dormant_pct": 100.0 * float(cnt) / float(num_neurons),
        }

    cos_mat = compute_cosine_similarity_matrix(A)
    pearson_mat = compute_pearson_correlation_matrix(A)
    zero_norm_cnt = int(np.sum(np.linalg.norm(A, axis=0) == 0.0))
    const_cnt = int(np.sum(np.ptp(A, axis=0) == 0.0))

    in_stats = _summarize_distribution(in_norms)
    in_stats["mean"] = float(np.mean(in_norms))
    out_stats = _summarize_distribution(out_norms)
    out_stats["mean"] = float(np.mean(out_norms))
    b_stats = _summarize_distribution(b1)
    b_stats["mean"] = float(np.mean(b1))

    return ParameterAndSimilarityDiagnostics(
        num_hidden_neurons=num_neurons,
        dormancy_by_threshold=dormancy_map,
        input_weight_norm_stats=in_stats,
        output_weight_norm_stats=out_stats,
        bias_stats=b_stats,
        cosine_similarity_summary=_summarize_offdiag_similarity(cos_mat, high_threshold=0.8),
        pearson_correlation_summary=_summarize_offdiag_similarity(pearson_mat, high_threshold=0.5),
        activation_effective_rank=_compute_activation_effective_rank(A),
        zero_norm_neuron_count=zero_norm_cnt,
        constant_neuron_count=const_cnt,
    )
