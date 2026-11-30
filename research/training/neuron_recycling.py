"""Controlled hidden-neuron selection, pathway recycling, and Adam state handling.

Designed for Milestone 15's paired intervention pilot on ``BaselineMLP``
(``input -> fc1 -> ReLU -> fc2 -> output``). Provides:

- Deterministic historical-training-only selection activation collection
  (explicitly rejecting test sets, probe tasks, or future tasks).
- Three preregistered selection strategies (random, operational dormancy <= 1%,
  and top-5 absolute Pearson correlation heuristic with explicit constant/NaN policy).
- Per-neuron pathway resetting matching ``BaselineMLP``'s ``nn.Linear``
  Kaiming-uniform scaling (`bound = 1 / sqrt(fan_in)`), resetting ONLY
  ``fc1.weight[selected, :]``, ``fc1.bias[selected]``, and
  ``fc2.weight[:, selected]`` while preserving all unrelated parameters and ``fc2.bias``.
- Slice-level Adam optimizer-state moment clearing (`exp_avg`, `exp_avg_sq`) for
  recycled slices without resetting unrelated neuron moments or ``fc2.bias``,
  plus explicit parameter/optimizer invariant audits and SHA-256 verification.
"""

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from research.analysis.neuron_diagnostics import (
    collect_hidden_activations,
    sample_diagnostic_indices,
)
from research.datasets.tasks import TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import MAX_SEED, make_torch_generator, synchronize_device
from src.neuron_analysis import compute_pearson_correlation_matrix


def sha256_file(path: Any) -> str:
    """Return hex SHA-256 digest of a file on disk without modifying it."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_tensor(tensor: torch.Tensor) -> str:
    """Return deterministic SHA-256 hex digest of a tensor's CPU byte layout."""
    arr = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _validate_selected_indices(
    selected_indices: list[int] | tuple[int, ...] | np.ndarray,
    hidden_dim: int,
) -> tuple[int, ...]:
    """Validate sorted unique 0-based hidden neuron indices within [0, hidden_dim)."""
    validated: list[int] = []
    seen: set[int] = set()
    for raw in selected_indices:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"Neuron indices must be integers, got {raw!r}.")
        idx = int(raw)
        if not (0 <= idx < hidden_dim):
            raise ValueError(
                f"Neuron index {idx} out of bounds for hidden_dim={hidden_dim}."
            )
        if idx in seen:
            raise ValueError(f"Duplicate neuron index {idx} in selection.")
        seen.add(idx)
        validated.append(idx)
    return tuple(sorted(validated))


def _validate_activations_matrix(activations: np.ndarray) -> np.ndarray:
    """Validate finite 2D (N, H) numpy activation array."""
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"Expected non-empty 2D (num_samples, hidden_dim) activations, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Activations matrix contains non-finite values.")
    return arr


@dataclass(frozen=True)
class HistoricalSelectionData:
    """Historical training activation matrix and strict provenance metadata."""

    activations: np.ndarray
    num_samples: int
    hidden_dim: int
    samples_per_task: int
    task_ids: tuple[str, ...]
    sampling_seed: int
    collection_time_sec: float
    data_source_policy: str
    per_task_sample_counts: dict[str, int]
    excluded_sources: tuple[str, ...]

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "num_samples": int(self.num_samples),
            "hidden_dim": int(self.hidden_dim),
            "samples_per_task": int(self.samples_per_task),
            "task_ids": list(self.task_ids),
            "sampling_seed": int(self.sampling_seed),
            "collection_time_sec": float(self.collection_time_sec),
            "data_source_policy": self.data_source_policy,
            "per_task_sample_counts": dict(self.per_task_sample_counts),
            "excluded_sources": list(self.excluded_sources),
            "activations_sha256": hashlib.sha256(
                self.activations.astype(np.float32).tobytes()
            ).hexdigest(),
        }


def collect_historical_selection_activations(
    model: BaselineMLP,
    history_sequence: TaskSequence,
    *,
    samples_per_task: int = 100,
    sampling_seed: int = 15000,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
    max_task_index: int | None = None,
) -> HistoricalSelectionData:
    """Collect balanced hidden activations strictly from historical ``train_dataset`` splits.

    Guardrails:
        - Reads ONLY ``task.train_dataset`` for ``task_index <= max_task_index``
          (defaults to all tasks in ``history_sequence``).
        - Never accesses ``test_dataset``, unseen probe datasets, labels for
          selection, or future tasks.
        - Runs strictly in ``eval()`` + ``torch.no_grad()`` without altering weights.
    """
    if isinstance(samples_per_task, bool) or samples_per_task < 1:
        raise ValueError(f"samples_per_task must be >= 1, got {samples_per_task!r}.")
    if isinstance(sampling_seed, bool) or not (0 <= sampling_seed <= MAX_SEED):
        raise ValueError(f"sampling_seed must be in [0, {MAX_SEED}], got {sampling_seed!r}.")
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}.")

    tasks_list = list(history_sequence)
    if not tasks_list:
        raise ValueError("history_sequence must be non-empty.")

    limit_idx = (len(tasks_list) - 1) if max_task_index is None else int(max_task_index)
    if limit_idx < 0 or limit_idx >= len(tasks_list):
        raise ValueError(
            f"max_task_index={limit_idx} out of bounds for {len(tasks_list)} tasks."
        )
    eligible_tasks = tasks_list[: limit_idx + 1]

    resolved = device if isinstance(device, torch.device) else torch.device(device)
    synchronize_device(resolved)
    start = time.perf_counter()

    blocks: list[np.ndarray] = []
    task_ids: list[str] = []
    counts: dict[str, int] = {}

    for task in eligible_tasks:
        # Strictly require train_dataset and verify train_dataset != test_dataset object.
        if task.train_dataset is task.test_dataset:
            raise ValueError(
                f"Task {task.task_id!r} shares identical train_dataset and test_dataset object."
            )
        ds = task.train_dataset
        indices = sample_diagnostic_indices(
            dataset_size=len(ds),
            sample_size=min(samples_per_task, len(ds)),
            seed=sampling_seed,
            task_index=task.task_index,
        )
        subset = Subset(ds, indices.tolist())
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
        acts, _ = collect_hidden_activations(model, loader, resolved)
        blocks.append(acts)
        task_ids.append(task.task_id)
        counts[task.task_id] = int(acts.shape[0])

    synchronize_device(resolved)
    elapsed = time.perf_counter() - start
    combined = np.concatenate(blocks, axis=0)

    return HistoricalSelectionData(
        activations=combined,
        num_samples=int(combined.shape[0]),
        hidden_dim=int(combined.shape[1]),
        samples_per_task=int(samples_per_task),
        task_ids=tuple(task_ids),
        sampling_seed=int(sampling_seed),
        collection_time_sec=float(elapsed),
        data_source_policy="historical_train_dataset_only_no_test_no_probe_no_future",
        per_task_sample_counts=counts,
        excluded_sources=(
            "historical_test_dataset",
            "probe_train_dataset",
            "probe_test_dataset",
            "probe_metrics",
            "future_tasks",
        ),
    )


@dataclass(frozen=True)
class NeuronSelectionResult:
    """Complete record of one neuron-selection rule execution."""

    algorithm: str
    hidden_dim: int
    requested_budget: int
    eligible_count: int
    selected_count: int
    budget_shortfall: int
    fraction_recycled: float
    selected_indices: tuple[int, ...]
    per_neuron_scores: tuple[float | None, ...]
    per_neuron_activation_rates: tuple[float, ...] | None
    score_definition: str
    undefined_policy: str
    undefined_neuron_count: int
    undefined_pair_count: int
    selection_time_sec: float
    selection_seed: int | None
    threshold_used: float | None = None
    top_k_used: int | None = None
    constant_neuron_indices: tuple[int, ...] = ()

    def to_serializable(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "hidden_dim": int(self.hidden_dim),
            "requested_budget": int(self.requested_budget),
            "eligible_count": int(self.eligible_count),
            "selected_count": int(self.selected_count),
            "budget_shortfall": int(self.budget_shortfall),
            "fraction_recycled": float(self.fraction_recycled),
            "selected_indices": list(self.selected_indices),
            "per_neuron_scores": list(self.per_neuron_scores),
            "per_neuron_activation_rates": (
                None
                if self.per_neuron_activation_rates is None
                else list(self.per_neuron_activation_rates)
            ),
            "score_definition": self.score_definition,
            "undefined_policy": self.undefined_policy,
            "undefined_neuron_count": int(self.undefined_neuron_count),
            "undefined_pair_count": int(self.undefined_pair_count),
            "selection_time_sec": float(self.selection_time_sec),
            "selection_seed": None if self.selection_seed is None else int(self.selection_seed),
            "threshold_used": None if self.threshold_used is None else float(self.threshold_used),
            "top_k_used": None if self.top_k_used is None else int(self.top_k_used),
            "constant_neuron_indices": list(self.constant_neuron_indices),
        }


def select_random_neurons(
    hidden_dim: int,
    budget: int,
    *,
    seed: int,
) -> NeuronSelectionResult:
    """Arm B: Uniformly sample ``budget`` distinct hidden neuron indices without replacement."""
    if isinstance(hidden_dim, bool) or hidden_dim < 1:
        raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim!r}.")
    if isinstance(budget, bool) or not (0 <= budget <= hidden_dim):
        raise ValueError(f"budget must lie in [0, {hidden_dim}], got {budget!r}.")
    if isinstance(seed, bool) or not (0 <= seed <= MAX_SEED):
        raise ValueError(f"seed must lie in [0, {MAX_SEED}], got {seed!r}.")

    start = time.perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed)]))
    chosen = tuple(sorted(int(x) for x in rng.choice(hidden_dim, size=budget, replace=False)))
    chosen_set = set(chosen)
    elapsed = time.perf_counter() - start

    scores = tuple(1.0 if j in chosen_set else 0.0 for j in range(hidden_dim))
    return NeuronSelectionResult(
        algorithm="random",
        hidden_dim=hidden_dim,
        requested_budget=budget,
        eligible_count=hidden_dim,
        selected_count=len(chosen),
        budget_shortfall=budget - len(chosen),
        fraction_recycled=float(len(chosen)) / float(hidden_dim),
        selected_indices=chosen,
        per_neuron_scores=scores,
        per_neuron_activation_rates=None,
        score_definition="uniform_random_without_replacement_indicator (1.0=selected, 0.0=not_selected)",
        undefined_policy="not_applicable",
        undefined_neuron_count=0,
        undefined_pair_count=0,
        selection_time_sec=float(elapsed),
        selection_seed=int(seed),
    )


def select_dormant_neurons(
    activations: np.ndarray,
    budget: int,
    *,
    dormancy_threshold: float = 0.01,
) -> NeuronSelectionResult:
    """Arm C: Select up to ``budget`` operationally dormant neurons (rate <= threshold).

    Strictly adheres to the no-relaxation invariant: if fewer than ``budget``
    neurons satisfy ``activation_rate <= dormancy_threshold``, only those eligible
    neurons are selected and ``budget_shortfall`` records the deficit explicitly.
    """
    A = _validate_activations_matrix(activations)
    hidden_dim = int(A.shape[1])
    if isinstance(budget, bool) or not (0 <= budget <= hidden_dim):
        raise ValueError(f"budget must lie in [0, {hidden_dim}], got {budget!r}.")
    if (
        isinstance(dormancy_threshold, bool)
        or not np.isfinite(dormancy_threshold)
        or not (0.0 <= dormancy_threshold <= 1.0)
    ):
        raise ValueError(
            f"dormancy_threshold must lie in [0, 1], got {dormancy_threshold!r}."
        )

    start = time.perf_counter()
    rates = np.mean(A > 0.0, axis=0, dtype=np.float64)
    mean_acts = np.mean(A, axis=0, dtype=np.float64)
    eligible_indices = [j for j in range(hidden_dim) if rates[j] <= dormancy_threshold]
    eligible_indices.sort(key=lambda j: (float(rates[j]), float(mean_acts[j]), j))
    chosen = tuple(sorted(eligible_indices[:budget]))
    elapsed = time.perf_counter() - start

    return NeuronSelectionResult(
        algorithm="dormancy",
        hidden_dim=hidden_dim,
        requested_budget=budget,
        eligible_count=len(eligible_indices),
        selected_count=len(chosen),
        budget_shortfall=budget - len(chosen),
        fraction_recycled=float(len(chosen)) / float(hidden_dim),
        selected_indices=chosen,
        per_neuron_scores=tuple(float(x) for x in rates.tolist()),
        per_neuron_activation_rates=tuple(float(x) for x in rates.tolist()),
        score_definition=f"historical_activation_rate = mean(A[:, j] > 0) sorted ascending; eligible if <= {dormancy_threshold}",
        undefined_policy="zero_activation_neurons_have_rate_0_and_remain_eligible",
        undefined_neuron_count=0,
        undefined_pair_count=0,
        selection_time_sec=float(elapsed),
        selection_seed=None,
        threshold_used=float(dormancy_threshold),
    )


def select_similarity_neurons(
    activations: np.ndarray,
    budget: int,
    *,
    top_k: int = 5,
) -> NeuronSelectionResult:
    """Arm D: Select top-``budget`` neurons by mean of top-``top_k`` off-diagonal |Pearson r|.

    Explicit Undefined-Correlation Policy:
        Constant neurons (zero sample variance across the historical sample) have
        all-NaN rows in ``compute_pearson_correlation_matrix``. They are flagged as
        ``is_constant=True`` with ``per_neuron_scores[j] = None`` and excluded from
        the similarity ranking (never assigned fabricated correlation values).
        Among non-constant neurons, any NaN entries arising from pairing with a
        constant neuron are excluded before extracting the ``top_k`` largest finite
        off-diagonal ``|r|`` values.
    """
    A = _validate_activations_matrix(activations)
    hidden_dim = int(A.shape[1])
    if isinstance(budget, bool) or not (0 <= budget <= hidden_dim):
        raise ValueError(f"budget must lie in [0, {hidden_dim}], got {budget!r}.")
    if isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}.")

    start = time.perf_counter()
    corr = compute_pearson_correlation_matrix(A)
    rates = np.mean(A > 0.0, axis=0, dtype=np.float64)

    n_samples = A.shape[0]
    if n_samples < 2:
        # All neurons are constant across 1 sample; all correlations are NaN.
        is_constant = np.ones(hidden_dim, dtype=bool)
    else:
        is_constant = np.ptp(A, axis=0) == 0.0

    upper_idx = np.triu_indices(hidden_dim, k=1)
    upper_vals = corr[upper_idx]
    undefined_pair_count = int(np.sum(np.isnan(upper_vals)))

    scores: list[float | None] = []
    valid_candidates: list[tuple[float, int]] = []
    constant_indices: list[int] = []

    for j in range(hidden_dim):
        if is_constant[j]:
            scores.append(None)
            constant_indices.append(j)
            continue
        row = corr[j].copy()
        row[j] = np.nan
        finite_abs = np.abs(row[np.isfinite(row)])
        if finite_abs.size == 0:
            scores.append(None)
            constant_indices.append(j)
            continue
        k_eff = min(top_k, int(finite_abs.size))
        top_vals = np.sort(finite_abs)[-k_eff:]
        score_j = float(np.mean(top_vals))
        scores.append(score_j)
        valid_candidates.append((score_j, j))

    valid_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    chosen = tuple(sorted(j for _, j in valid_candidates[:budget]))
    elapsed = time.perf_counter() - start

    return NeuronSelectionResult(
        algorithm="similarity",
        hidden_dim=hidden_dim,
        requested_budget=budget,
        eligible_count=len(valid_candidates),
        selected_count=len(chosen),
        budget_shortfall=budget - len(chosen),
        fraction_recycled=float(len(chosen)) / float(hidden_dim),
        selected_indices=chosen,
        per_neuron_scores=tuple(scores),
        per_neuron_activation_rates=tuple(float(x) for x in rates.tolist()),
        score_definition=(
            f"mean_top_{top_k}_finite_offdiag_abs_pearson_correlation_across_historical_activations"
        ),
        undefined_policy=(
            "constant_neurons_produce_nan_rows_and_receive_score_None_excluded_from_similarity_selection;"
            "nan_offdiag_entries_excluded_before_top_k_mean"
        ),
        undefined_neuron_count=len(constant_indices),
        undefined_pair_count=undefined_pair_count,
        selection_time_sec=float(elapsed),
        selection_seed=None,
        top_k_used=int(top_k),
        constant_neuron_indices=tuple(constant_indices),
    )


@dataclass(frozen=True)
class ParameterResetAudit:
    """Verification record proving parameter isolation during neuron recycling."""

    selected_indices: tuple[int, ...]
    num_recycled_neurons: int
    total_modified_parameters: int
    fc1_weight_elements_modified: int
    fc1_bias_elements_modified: int
    fc2_weight_elements_modified: int
    fc2_bias_elements_modified: int
    init_scheme: str
    reset_seed: int
    reset_time_sec: float
    unrelated_fc1_weight_unchanged: bool
    unrelated_fc1_bias_unchanged: bool
    unrelated_fc2_weight_unchanged: bool
    fc2_bias_unchanged: bool
    selected_params_changed: bool
    before_full_sha256: dict[str, str]
    after_full_sha256: dict[str, str]
    modified_locations: tuple[str, ...]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "selected_indices": list(self.selected_indices),
            "num_recycled_neurons": int(self.num_recycled_neurons),
            "total_modified_parameters": int(self.total_modified_parameters),
            "fc1_weight_elements_modified": int(self.fc1_weight_elements_modified),
            "fc1_bias_elements_modified": int(self.fc1_bias_elements_modified),
            "fc2_weight_elements_modified": int(self.fc2_weight_elements_modified),
            "fc2_bias_elements_modified": int(self.fc2_bias_elements_modified),
            "init_scheme": self.init_scheme,
            "reset_seed": int(self.reset_seed),
            "reset_time_sec": float(self.reset_time_sec),
            "unrelated_fc1_weight_unchanged": bool(self.unrelated_fc1_weight_unchanged),
            "unrelated_fc1_bias_unchanged": bool(self.unrelated_fc1_bias_unchanged),
            "unrelated_fc2_weight_unchanged": bool(self.unrelated_fc2_weight_unchanged),
            "fc2_bias_unchanged": bool(self.fc2_bias_unchanged),
            "selected_params_changed": bool(self.selected_params_changed),
            "before_full_sha256": dict(self.before_full_sha256),
            "after_full_sha256": dict(self.after_full_sha256),
            "modified_locations": list(self.modified_locations),
        }


def reset_hidden_neurons(
    model: BaselineMLP,
    selected_indices: list[int] | tuple[int, ...] | np.ndarray,
    *,
    seed: int,
    init_mode: str = "linear_default",
    zero_bias: bool = False,
    zero_outgoing: bool = False,
) -> ParameterResetAudit:
    """Reinitialize ONLY the complete parameter pathway of ``selected_indices``.

    Supported Initialization Modes:
        - ``"linear_default"`` (M15 default): PyTorch ``nn.Linear`` scaling
          (``kaiming_uniform_(a=sqrt(5))``, bound ``1/sqrt(fan_in)``).
        - ``"kaiming_relu"`` (M17/M18 ReDo & CBP): He/Kaiming ReLU uniform scaling
          for ``fc1.weight[j, :]`` (bound ``sqrt(6 / input_dim)``, exact gain ``sqrt(2)``).

    Bias & Outgoing Options:
        - ``zero_bias=True`` sets ``fc1.bias[j] = 0.0`` (default ``False`` samples ``U(-1/sqrt(input_dim), +1/sqrt(input_dim))``).
        - ``zero_outgoing=True`` sets ``fc2.weight[:, j] = 0.0`` per ReDo (Sokar et al., 2023)
          and CBP (Dohare et al., 2024) so recycling instantaneously preserves current outputs.
    """
    if not isinstance(model, BaselineMLP):
        raise TypeError(f"Expected BaselineMLP, got {type(model).__name__}.")
    if isinstance(seed, bool) or not (0 <= seed <= MAX_SEED):
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed!r}.")
    if init_mode not in ("linear_default", "kaiming_relu"):
        raise ValueError(
            f"Unsupported init_mode={init_mode!r}; expected 'linear_default' or 'kaiming_relu'."
        )

    selected = _validate_selected_indices(selected_indices, model.hidden_dim)
    before_hashes = {
        name: _sha256_tensor(param) for name, param in model.named_parameters()
    }
    w1_before = model.fc1.weight.detach().cpu().clone()
    b1_before = model.fc1.bias.detach().cpu().clone()
    w2_before = model.fc2.weight.detach().cpu().clone()
    b2_before = model.fc2.bias.detach().cpu().clone()

    device = model.fc1.weight.device
    dtype = model.fc1.weight.dtype
    bound_fc1 = (
        math.sqrt(6.0 / float(model.input_dim))
        if init_mode == "kaiming_relu"
        else 1.0 / math.sqrt(float(model.input_dim))
    )
    bound_fc2 = 1.0 / math.sqrt(float(model.hidden_dim))
    synchronize_device(device)
    start = time.perf_counter()

    if selected:
        gen = make_torch_generator(seed)

        new_w1_rows = torch.empty((len(selected), model.input_dim), dtype=dtype).uniform_(
            -bound_fc1, bound_fc1, generator=gen
        )
        if zero_bias:
            new_b1_vals = torch.zeros((len(selected),), dtype=dtype)
        else:
            bias_bound = 1.0 / math.sqrt(float(model.input_dim))
            new_b1_vals = torch.empty((len(selected),), dtype=dtype).uniform_(
                -bias_bound, bias_bound, generator=gen
            )
        if zero_outgoing:
            new_w2_cols = torch.zeros((model.output_dim, len(selected)), dtype=dtype)
        else:
            new_w2_cols = torch.empty((model.output_dim, len(selected)), dtype=dtype).uniform_(
                -bound_fc2, bound_fc2, generator=gen
            )

        idx_tensor = torch.tensor(selected, dtype=torch.long, device=device)
        with torch.no_grad():
            model.fc1.weight[idx_tensor, :] = new_w1_rows.to(device=device)
            model.fc1.bias[idx_tensor] = new_b1_vals.to(device=device)
            model.fc2.weight[:, idx_tensor] = new_w2_cols.to(device=device)

    synchronize_device(device)
    elapsed = time.perf_counter() - start

    after_hashes = {
        name: _sha256_tensor(param) for name, param in model.named_parameters()
    }
    w1_after = model.fc1.weight.detach().cpu()
    b1_after = model.fc1.bias.detach().cpu()
    w2_after = model.fc2.weight.detach().cpu()
    b2_after = model.fc2.bias.detach().cpu()

    all_idx = set(range(model.hidden_dim))
    keep = sorted(all_idx - set(selected))
    keep_t = torch.tensor(keep, dtype=torch.long) if keep else torch.tensor([], dtype=torch.long)

    unrelated_w1_ok = True if not keep else bool(torch.equal(w1_before[keep_t, :], w1_after[keep_t, :]))
    unrelated_b1_ok = True if not keep else bool(torch.equal(b1_before[keep_t], b1_after[keep_t]))
    unrelated_w2_ok = True if not keep else bool(torch.equal(w2_before[:, keep_t], w2_after[:, keep_t]))
    b2_ok = bool(torch.equal(b2_before, b2_after))

    if selected:
        sel_t = torch.tensor(selected, dtype=torch.long)
        sel_changed = (
            not torch.equal(w1_before[sel_t, :], w1_after[sel_t, :])
            or not torch.equal(b1_before[sel_t], b1_after[sel_t])
            or not torch.equal(w2_before[:, sel_t], w2_after[:, sel_t])
        )
    else:
        sel_changed = True

    if not (unrelated_w1_ok and unrelated_b1_ok and unrelated_w2_ok and b2_ok):
        raise RuntimeError(
            "Parameter isolation invariant violated during neuron recycling!"
        )

    n_sel = len(selected)
    w1_mod = n_sel * model.input_dim
    b1_mod = n_sel
    w2_mod = n_sel * model.output_dim
    total_mod = w1_mod + b1_mod + w2_mod

    scheme_desc = (
        f"init_mode={init_mode} (fc1_bound={bound_fc1:.6f}), "
        f"zero_bias={zero_bias}, zero_outgoing={zero_outgoing}"
    )

    return ParameterResetAudit(
        selected_indices=selected,
        num_recycled_neurons=n_sel,
        total_modified_parameters=total_mod,
        fc1_weight_elements_modified=w1_mod,
        fc1_bias_elements_modified=b1_mod,
        fc2_weight_elements_modified=w2_mod,
        fc2_bias_elements_modified=0,
        init_scheme=scheme_desc,
        reset_seed=int(seed),
        reset_time_sec=float(elapsed),
        unrelated_fc1_weight_unchanged=unrelated_w1_ok,
        unrelated_fc1_bias_unchanged=unrelated_b1_ok,
        unrelated_fc2_weight_unchanged=unrelated_w2_ok,
        fc2_bias_unchanged=b2_ok,
        selected_params_changed=sel_changed,
        before_full_sha256=before_hashes,
        after_full_sha256=after_hashes,
        modified_locations=(
            (
                f"fc1.weight[{list(selected)}, :]",
                f"fc1.bias[{list(selected)}]",
                f"fc2.weight[:, {list(selected)}]",
            )
            if selected
            else ()
        ),
    )


@dataclass(frozen=True)
class OptimizerStateResetAudit:
    """Verification record for Adam optimizer-state slice handling."""

    optimizer_class: str
    preexisting_state: bool
    selected_indices: tuple[int, ...]
    state_elements_zeroed: int
    step_counter_policy: str
    unrelated_moments_unchanged: bool
    fc2_bias_state_unchanged: bool
    selected_moments_zeroed: bool
    reset_time_sec: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "optimizer_class": self.optimizer_class,
            "preexisting_state": bool(self.preexisting_state),
            "selected_indices": list(self.selected_indices),
            "state_elements_zeroed": int(self.state_elements_zeroed),
            "step_counter_policy": self.step_counter_policy,
            "unrelated_moments_unchanged": bool(self.unrelated_moments_unchanged),
            "fc2_bias_state_unchanged": bool(self.fc2_bias_state_unchanged),
            "selected_moments_zeroed": bool(self.selected_moments_zeroed),
            "reset_time_sec": float(self.reset_time_sec),
        }


def reset_adam_optimizer_state_for_neurons(
    optimizer: torch.optim.Optimizer,
    model: BaselineMLP,
    selected_indices: list[int] | tuple[int, ...] | np.ndarray,
) -> OptimizerStateResetAudit:
    """Clear Adam ``exp_avg`` and ``exp_avg_sq`` ONLY for recycled parameter slices.

    Audited Step-Counter & Fresh-State Handling:
        1. If ``optimizer.state`` is empty (as when a fresh probe optimizer is created
           at probe step 0 after loading weights-only M14 checkpoints), there are no
           stale moments anywhere; records ``preexisting_state=False`` cleanly.
        2. When ``optimizer.state`` IS populated for Adam (e.g., mid-training or unit-test
           online recycling), zeros ``exp_avg`` and ``exp_avg_sq`` on ``fc1.weight[sel, :]``,
           ``fc1.bias[sel]``, and ``fc2.weight[:, sel]``, leaves non-recycled slices and
           ``fc2.bias`` state untouched, and preserves PyTorch's parameter-wide scalar
           ``step`` tensor so bias correction for all surviving neurons is not corrupted.
    """
    if not isinstance(optimizer, torch.optim.Adam):
        raise TypeError(
            f"Expected torch.optim.Adam for Adam state slice reset, got {type(optimizer).__name__}."
        )
    if not isinstance(model, BaselineMLP):
        raise TypeError(f"Expected BaselineMLP, got {type(model).__name__}.")

    selected = _validate_selected_indices(selected_indices, model.hidden_dim)
    param_map = {
        "fc1.weight": model.fc1.weight,
        "fc1.bias": model.fc1.bias,
        "fc2.weight": model.fc2.weight,
        "fc2.bias": model.fc2.bias,
    }
    has_state = any(p in optimizer.state and bool(optimizer.state[p]) for p in param_map.values())
    device = model.fc1.weight.device
    synchronize_device(device)
    start = time.perf_counter()

    if not has_state or not selected:
        synchronize_device(device)
        elapsed = time.perf_counter() - start
        return OptimizerStateResetAudit(
            optimizer_class="Adam",
            preexisting_state=has_state,
            selected_indices=selected,
            state_elements_zeroed=0,
            step_counter_policy=(
                "empty_optimizer_state_at_probe_start_step_0"
                if not has_state
                else "no_neurons_selected_state_preserved"
            ),
            unrelated_moments_unchanged=True,
            fc2_bias_state_unchanged=True,
            selected_moments_zeroed=True,
            reset_time_sec=float(elapsed),
        )

    keep = sorted(set(range(model.hidden_dim)) - set(selected))
    keep_t_cpu = torch.tensor(keep, dtype=torch.long) if keep else None

    def _snapshot_keep(param: nn.Parameter, slice_mode: str) -> dict[str, torch.Tensor]:
        st = optimizer.state.get(param, {})
        snap: dict[str, torch.Tensor] = {}
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in st:
                continue
            t = st[key].detach().cpu()
            if slice_mode == "full":
                snap[key] = t.clone()
            elif keep_t_cpu is None:
                continue
            elif slice_mode == "row":
                snap[key] = t[keep_t_cpu, :].clone()
            elif slice_mode == "vec":
                snap[key] = t[keep_t_cpu].clone()
            elif slice_mode == "col":
                snap[key] = t[:, keep_t_cpu].clone()
        return snap

    snap_w1 = _snapshot_keep(model.fc1.weight, "row")
    snap_b1 = _snapshot_keep(model.fc1.bias, "vec")
    snap_w2 = _snapshot_keep(model.fc2.weight, "col")
    snap_b2 = _snapshot_keep(model.fc2.bias, "full")

    sel_t = torch.tensor(selected, dtype=torch.long, device=device)
    zeroed_elems = 0
    with torch.no_grad():
        for pname, ptensor, mode in (
            ("fc1.weight", model.fc1.weight, "row"),
            ("fc1.bias", model.fc1.bias, "vec"),
            ("fc2.weight", model.fc2.weight, "col"),
        ):
            st = optimizer.state.get(ptensor)
            if not st:
                continue
            for moment_key in ("exp_avg", "exp_avg_sq"):
                if moment_key not in st:
                    continue
                buf = st[moment_key]
                if mode == "row":
                    buf[sel_t, :] = 0.0
                    zeroed_elems += len(selected) * model.input_dim
                elif mode == "vec":
                    buf[sel_t] = 0.0
                    zeroed_elems += len(selected)
                elif mode == "col":
                    buf[:, sel_t] = 0.0
                    zeroed_elems += len(selected) * model.output_dim

    synchronize_device(device)
    elapsed = time.perf_counter() - start

    # Verify invariants on non-recycled slices & zeroed recycled slices.
    after_w1 = _snapshot_keep(model.fc1.weight, "row")
    after_b1 = _snapshot_keep(model.fc1.bias, "vec")
    after_w2 = _snapshot_keep(model.fc2.weight, "col")
    after_b2 = _snapshot_keep(model.fc2.bias, "full")

    unrelated_ok = (
        all(torch.equal(snap_w1[k], after_w1[k]) for k in snap_w1)
        and all(torch.equal(snap_b1[k], after_b1[k]) for k in snap_b1)
        and all(torch.equal(snap_w2[k], after_w2[k]) for k in snap_w2)
    )
    b2_ok = all(torch.equal(snap_b2[k], after_b2[k]) for k in snap_b2)

    sel_t_cpu = torch.tensor(selected, dtype=torch.long)
    sel_zeroed = True
    for pname, ptensor, mode in (
        ("fc1.weight", model.fc1.weight, "row"),
        ("fc1.bias", model.fc1.bias, "vec"),
        ("fc2.weight", model.fc2.weight, "col"),
    ):
        st = optimizer.state.get(ptensor, {})
        for moment_key in ("exp_avg", "exp_avg_sq"):
            if moment_key not in st:
                continue
            t = st[moment_key].detach().cpu()
            sl = (
                t[sel_t_cpu, :]
                if mode == "row"
                else t[sel_t_cpu]
                if mode == "vec"
                else t[:, sel_t_cpu]
            )
            if not torch.all(sl == 0.0):
                sel_zeroed = False

    if not (unrelated_ok and b2_ok and sel_zeroed):
        raise RuntimeError(
            "Adam optimizer-state isolation invariant violated during neuron recycling!"
        )

    return OptimizerStateResetAudit(
        optimizer_class="Adam",
        preexisting_state=True,
        selected_indices=selected,
        state_elements_zeroed=zeroed_elems,
        step_counter_policy="preserve_per_parameter_scalar_step_to_protect_surviving_neurons_bias_correction",
        unrelated_moments_unchanged=unrelated_ok,
        fc2_bias_state_unchanged=b2_ok,
        selected_moments_zeroed=sel_zeroed,
        reset_time_sec=float(elapsed),
    )
