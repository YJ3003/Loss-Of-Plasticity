"""Online four-arm neuron-recycling engine and resumable sequential trainer (M18).

Implements the comparative four-arm intervention protocol locked in M17:
- Arm A (`vanilla`): Standard sequential backpropagation (zero interventions).
- Arm B (`redo`): ReDo-style layer-mean normalized activation dormancy
  (Sokar et al., ICML 2023; arXiv:2302.12902).
- Arm C (`cbp`): Continual Backpropagation with running mean-corrected
  contribution utility, age/maturity protection, and fractional replacement
  rate rho (Dohare et al., Nature 2024; arXiv:2306.13812).
- Arm D (`utility_redundancy`): Joint mature-unit ranking combining CBP utility
  and historical-window top-k |Pearson r| similarity proxy.

All selection statistics strictly consume historical training batches only and
remain completely isolated from test splits, future tasks, and plasticity probes.
"""

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from research.datasets.tasks import TaskSequence
from research.models.mlp import BaselineMLP
from research.reproducibility import (
    MAX_SEED,
    get_git_reproducibility_info,
    resolve_device,
    set_seed,
    synchronize_device,
)
from research.training.baseline import (
    DEFAULT_CHECKPOINT_DIR,
    create_optimizer,
    evaluate_model,
    validate_optimizer_name,
)
from research.training.continual import (
    DEFAULT_RESULTS_DIR,
    ForgettingSummary,
    SequentialEpochRecord,
    SequentialExperimentResult,
    SequentialTrainingConfig,
    StageSummary,
    TaskEvaluationCell,
    _collect_environment_info,
    _write_accuracy_matrix_csv,
    _write_json,
    compute_forgetting_metrics,
    create_unique_experiment_id,
    get_git_commit_hash,
    save_stage_checkpoint,
)
from research.training.neuron_recycling import (
    reset_adam_optimizer_state_for_neurons,
    reset_hidden_neurons,
)
from src.neuron_analysis import compute_pearson_correlation_matrix


SUPPORTED_INTERVENTION_ARMS: tuple[str, ...] = (
    "vanilla",
    "redo",
    "cbp",
    "utility_redundancy",
)


def validate_arm_name(arm: str) -> str:
    """Validate and normalize an intervention arm name."""
    if not isinstance(arm, str):
        raise ValueError(
            f"arm must be one of {SUPPORTED_INTERVENTION_ARMS}, got {arm!r}."
        )
    normalized = arm.strip().lower()
    if normalized not in SUPPORTED_INTERVENTION_ARMS:
        raise ValueError(
            f"Unsupported arm={arm!r}; expected one of {SUPPORTED_INTERVENTION_ARMS}."
        )
    return normalized


@dataclass(frozen=True)
class OnlineInterventionConfig:
    """Locked M17 hyperparameters for the four online continual-learning arms."""

    arm: str = "vanilla"
    window_size: int = 512
    eval_frequency: int = 250
    redo_tau: float = 0.025
    ema_decay: float = 0.99
    maturity_threshold: int = 500
    replacement_rate: float = 1e-4
    utility_weight_alpha: float = 0.5
    top_k_correlations: int = 5
    init_mode: str = "kaiming_relu"
    zero_bias: bool = True
    zero_outgoing: bool = True
    reset_seed: int = 18_000

    def __post_init__(self) -> None:
        arm_norm = validate_arm_name(self.arm)
        object.__setattr__(self, "arm", arm_norm)
        for name, val, lo in (
            ("window_size", self.window_size, 2),
            ("eval_frequency", self.eval_frequency, 1),
            ("maturity_threshold", self.maturity_threshold, 0),
            ("top_k_correlations", self.top_k_correlations, 1),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < lo:
                raise ValueError(f"{name} must be integer >= {lo}, got {val!r}.")
        for fname, fval, strictly_pos in (
            ("redo_tau", self.redo_tau, True),
            ("replacement_rate", self.replacement_rate, True),
        ):
            if (
                isinstance(fval, bool)
                or not np.isfinite(fval)
                or (fval <= 0.0 if strictly_pos else fval < 0.0)
            ):
                raise ValueError(f"{fname} must be finite positive float, got {fval!r}.")
        if (
            isinstance(self.ema_decay, bool)
            or not np.isfinite(self.ema_decay)
            or not (0.0 <= self.ema_decay < 1.0)
        ):
            raise ValueError(
                f"ema_decay must lie in [0, 1), got {self.ema_decay!r}."
            )
        if (
            isinstance(self.utility_weight_alpha, bool)
            or not np.isfinite(self.utility_weight_alpha)
            or not (0.0 <= self.utility_weight_alpha <= 1.0)
        ):
            raise ValueError(
                f"utility_weight_alpha must lie in [0, 1], got {self.utility_weight_alpha!r}."
            )
        if self.init_mode not in ("kaiming_relu", "linear_default"):
            raise ValueError(
                f"init_mode must be 'kaiming_relu' or 'linear_default', got {self.init_mode!r}."
            )
        if (
            isinstance(self.reset_seed, bool)
            or not isinstance(self.reset_seed, int)
            or not (0 <= self.reset_seed <= MAX_SEED)
        ):
            raise ValueError(
                f"reset_seed must lie in [0, {MAX_SEED}], got {self.reset_seed!r}."
            )

    def to_serializable(self) -> dict[str, Any]:
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in asdict(self).items()}


def rank_percentiles_01(values: np.ndarray) -> np.ndarray:
    """Convert 1D finite array to deterministic average-rank percentiles in [0, 1].

    Convention:
        - Lowest value maps to ``0.0``, highest maps to ``1.0`` (divided by ``n - 1``).
        - Ties share exact average percentile rank via mergesort.
        - If ``n == 1`` or all entries are identical, returns ``0.5`` everywhere.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if n == 1 or np.ptp(arr) == 0.0:
        return np.full((n,), 0.5, dtype=np.float64)

    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks / float(n - 1)


def compute_redo_normalized_scores(
    activations: np.ndarray,
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Compute ReDo layer-normalized activation scores (Sokar et al., 2023).

    Returns:
        ``(normalized_scores, mean_magnitudes, layer_mean, denominator_zero_fallback)``
    """
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D activations, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Activations contain non-finite values.")

    mean_mags = np.mean(np.abs(arr), axis=0, dtype=np.float64)
    layer_mean = float(np.mean(mean_mags))
    if layer_mean <= eps or not np.isfinite(layer_mean):
        return np.zeros_like(mean_mags), mean_mags, 0.0, True
    scores = mean_mags / layer_mean
    return scores, mean_mags, layer_mean, False


def compute_top_k_correlation_proxy(
    activations: np.ndarray,
    *,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute per-neuron mean of top-k finite off-diagonal |Pearson r|.

    Undefined / Constant Policy:
        - Self-correlation ``r[i, i]`` is always excluded.
        - Zero-variance (constant) neurons have all-NaN rows in Pearson correlation;
          they are flagged as ``is_constant[i] = True`` and assigned ``R[i] = 0.0``.
        - For non-constant neurons, NaN pairs (with constant peers) are ignored.
          If ``m >= 1`` finite off-diagonal pairs exist, averages the ``min(top_k, m)``
          largest ``|r[i, j]|``. If none exist (e.g., all peers constant), ``R[i] = 0.0``.
    """
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D activations, got {arr.shape}.")
    n_samples, hidden_dim = arr.shape
    if n_samples < 2:
        return (
            np.zeros((hidden_dim,), dtype=np.float64),
            np.ones((hidden_dim,), dtype=bool),
            np.zeros((hidden_dim,), dtype=np.int64),
            hidden_dim * (hidden_dim - 1) // 2,
        )

    corr = compute_pearson_correlation_matrix(arr)
    is_constant = np.ptp(arr, axis=0) == 0.0
    upper_idx = np.triu_indices(hidden_dim, k=1)
    undefined_pairs = int(np.sum(np.isnan(corr[upper_idx])))

    r_scores = np.zeros((hidden_dim,), dtype=np.float64)
    finite_counts = np.zeros((hidden_dim,), dtype=np.int64)
    for i in range(hidden_dim):
        if is_constant[i]:
            r_scores[i] = 0.0
            continue
        row = corr[i].copy()
        row[i] = np.nan
        finite_abs = np.abs(row[np.isfinite(row)])
        finite_counts[i] = int(finite_abs.size)
        if finite_abs.size == 0:
            r_scores[i] = 0.0
            continue
        k_eff = min(top_k, int(finite_abs.size))
        r_scores[i] = float(np.mean(np.sort(finite_abs)[-k_eff:]))

    return r_scores, is_constant, finite_counts, undefined_pairs


class _RollingTrainingWindow:
    """Fixed-capacity FIFO buffer holding recent historical training inputs on CPU."""

    def __init__(self, max_samples: int) -> None:
        self.max_samples = int(max_samples)
        self._buffer: torch.Tensor | None = None

    def append(self, x_batch: torch.Tensor) -> None:
        cpu_x = x_batch.detach().cpu().to(dtype=torch.float32)
        if self._buffer is None:
            self._buffer = cpu_x[-self.max_samples :].clone()
        else:
            combined = torch.cat([self._buffer, cpu_x], dim=0)
            self._buffer = combined[-self.max_samples :].clone()

    @property
    def size(self) -> int:
        return 0 if self._buffer is None else int(self._buffer.shape[0])

    def get_tensor(self) -> torch.Tensor:
        if self._buffer is None or self.size == 0:
            raise RuntimeError("Training window is empty; cannot evaluate activations.")
        return self._buffer

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_samples": self.max_samples,
            "buffer": None if self._buffer is None else self._buffer.clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_samples = int(state["max_samples"])
        buf = state.get("buffer")
        self._buffer = None if buf is None else buf.detach().cpu().to(dtype=torch.float32).clone()


class OnlineInterventionEngine:
    """Unified stateful tracker & replacement scheduler for Arms A, B, C, and D."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        config: OnlineInterventionConfig,
        experiment_id: str,
    ) -> None:
        if isinstance(hidden_dim, bool) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim!r}.")
        self.hidden_dim = int(hidden_dim)
        self.config = config
        self.experiment_id = str(experiment_id)

        self.global_step: int = 0
        self.evaluation_intervals_run: int = 0
        self.total_replacements: int = 0
        self.replacements_per_task: dict[int, int] = {}
        self.replacements_per_neuron: np.ndarray = np.zeros(self.hidden_dim, dtype=np.int64)
        self.replacement_events: list[dict[str, Any]] = []
        self.interval_logs: list[dict[str, Any]] = []

        # Per-neuron CBP / Utility+Redundancy tracking state:
        # age[i] = number of mini-batch gradient steps since creation / reset.
        self.age: np.ndarray = np.zeros(self.hidden_dim, dtype=np.int64)
        # mean_act[i] = EMA f_i of batch hidden activations.
        self.mean_act: np.ndarray = np.zeros(self.hidden_dim, dtype=np.float64)
        # utility[i] = EMA u_i of mean-corrected contribution utility.
        self.utility: np.ndarray = np.zeros(self.hidden_dim, dtype=np.float64)
        self.replacement_accumulator: float = 0.0

        self.input_window = _RollingTrainingWindow(max_samples=self.config.window_size)
        self.total_intervention_time_sec: float = 0.0

    def _next_reset_seed(self) -> int:
        return (self.config.reset_seed + self.global_step * 997 + self.total_replacements) % (
            MAX_SEED + 1
        )

    def _bias_corrected_utility(self) -> np.ndarray:
        """Compute bias-corrected CBP utility u_hat_i = u_i / (1 - eta^{age_i})."""
        out = np.zeros(self.hidden_dim, dtype=np.float64)
        active = self.age > 0
        if np.any(active):
            denom = 1.0 - np.power(self.config.ema_decay, self.age[active].astype(np.float64))
            safe_denom = np.maximum(denom, 1e-12)
            out[active] = self.utility[active] / safe_denom
        return out

    def _update_cbp_trackers(
        self,
        *,
        batch_hidden: torch.Tensor,
        model: BaselineMLP,
    ) -> None:
        """Update CBP age, EMA mean activation, and mean-corrected contribution utility."""
        eta = self.config.ema_decay
        self.age += 1

        with torch.no_grad():
            h_mean = batch_hidden.detach().mean(dim=0).cpu().to(dtype=torch.float64).numpy()
            outgoing_l1 = (
                model.fc2.weight.detach().abs().sum(dim=0).cpu().to(dtype=torch.float64).numpy()
            )

        self.mean_act = eta * self.mean_act + (1.0 - eta) * h_mean
        bias_corr = np.maximum(
            1.0 - np.power(eta, self.age.astype(np.float64)),
            1e-12,
        )
        f_hat = self.mean_act / bias_corr
        inst_util = np.abs(h_mean - f_hat) * outgoing_l1
        self.utility = eta * self.utility + (1.0 - eta) * inst_util

    @torch.no_grad()
    def _collect_window_activations(
        self,
        model: BaselineMLP,
        device: torch.device,
    ) -> np.ndarray:
        """Run eval() + no_grad() forward pass on recent historical training window."""
        was_training = model.training
        model.eval()
        try:
            x = self.input_window.get_tensor().to(device)
            flat = model.flatten(x)
            acts = model.activation(model.fc1(flat)).detach().cpu().numpy().astype(np.float64)
            return acts
        finally:
            model.train(was_training)

    def _apply_replacement(
        self,
        *,
        model: BaselineMLP,
        optimizer: torch.optim.Optimizer,
        task_index: int,
        selected: tuple[int, ...],
        reason: str,
        selection_scores: dict[int, float | None],
        utility_scores: dict[int, float | None],
        redundancy_scores: dict[int, float | None],
        dormancy_scores: dict[int, float | None],
    ) -> None:
        if not selected:
            return

        reset_seed = self._next_reset_seed()
        ages_before = {i: int(self.age[i]) for i in selected}

        p_audit = reset_hidden_neurons(
            model,
            selected,
            seed=reset_seed,
            init_mode=self.config.init_mode,
            zero_bias=self.config.zero_bias,
            zero_outgoing=self.config.zero_outgoing,
        )
        if isinstance(optimizer, torch.optim.Adam):
            o_audit = reset_adam_optimizer_state_for_neurons(optimizer, model, selected)
            opt_desc = f"Adam slices zeroed (preexisting={o_audit.preexisting_state}, step_policy={o_audit.step_counter_policy})"
        else:
            opt_desc = f"{type(optimizer).__name__}_no_adam_moments"

        # Reset neuron-specific tracking state cleanly for revived units.
        for idx in selected:
            self.age[idx] = 0
            self.mean_act[idx] = 0.0
            self.utility[idx] = 0.0
            self.replacements_per_neuron[idx] += 1
            self.total_replacements += 1
            self.replacements_per_task[task_index] = (
                self.replacements_per_task.get(task_index, 0) + 1
            )
            self.replacement_events.append(
                {
                    "experiment_id": self.experiment_id,
                    "arm": self.config.arm,
                    "global_step": int(self.global_step),
                    "task_index": int(task_index),
                    "neuron_index": int(idx),
                    "selection_score": selection_scores.get(idx),
                    "utility_score": utility_scores.get(idx),
                    "redundancy_score": redundancy_scores.get(idx),
                    "dormancy_score": dormancy_scores.get(idx),
                    "age_before_replacement": ages_before[idx],
                    "reason": reason,
                    "init_scheme": p_audit.init_scheme,
                    "optimizer_reset_detail": opt_desc,
                }
            )

    def after_step(
        self,
        *,
        model: BaselineMLP,
        optimizer: torch.optim.Optimizer,
        batch_images: torch.Tensor,
        batch_hidden: torch.Tensor,
        task_index: int,
        device: torch.device,
    ) -> int:
        """Advance step tracking and execute any scheduled/eligible replacements."""
        self.global_step += 1
        arm = self.config.arm
        if arm == "vanilla":
            return 0

        t0 = time.perf_counter()
        self.input_window.append(batch_images)
        replacements_this_step = 0

        if arm in ("cbp", "utility_redundancy"):
            self._update_cbp_trackers(batch_hidden=batch_hidden, model=model)
            mature_mask = self.age >= self.config.maturity_threshold
            n_mature = int(np.sum(mature_mask))
            self.replacement_accumulator += self.config.replacement_rate * float(n_mature)
        else:
            mature_mask = self.age >= 0
            n_mature = self.hidden_dim

        # Periodic interval evaluation at exact F-step cadence (ReDo & Utility+Redundancy).
        is_interval = (self.global_step % self.config.eval_frequency) == 0

        if arm == "redo" and is_interval:
            self.evaluation_intervals_run += 1
            acts = self._collect_window_activations(model, device)
            s_scores, mean_mags, layer_mean, denom_zero = compute_redo_normalized_scores(acts)
            eligible = tuple(
                i for i in range(self.hidden_dim) if s_scores[i] <= self.config.redo_tau
            )
            self._apply_replacement(
                model=model,
                optimizer=optimizer,
                task_index=task_index,
                selected=eligible,
                reason=(
                    "redo_denominator_zero_fallback"
                    if denom_zero
                    else f"redo_normalized_score_le_{self.config.redo_tau}"
                ),
                selection_scores={i: float(s_scores[i]) for i in eligible},
                utility_scores={},
                redundancy_scores={},
                dormancy_scores={i: float(s_scores[i]) for i in eligible},
            )
            replacements_this_step = len(eligible)
            self.interval_logs.append(
                {
                    "experiment_id": self.experiment_id,
                    "arm": arm,
                    "global_step": int(self.global_step),
                    "task_index": int(task_index),
                    "window_samples": self.input_window.size,
                    "eligible_count": len(eligible),
                    "replaced_count": len(eligible),
                    "accumulator_after": 0.0,
                    "layer_mean_activation": float(layer_mean),
                    "mean_score": float(np.mean(s_scores)),
                    "min_score": float(np.min(s_scores)),
                    "max_score": float(np.max(s_scores)),
                    "note": "denom_zero_fallback" if denom_zero else "ok",
                }
            )

        elif arm == "cbp":
            u_hat = self._bias_corrected_utility()
            num_to_replace = (
                min(n_mature, int(math.floor(self.replacement_accumulator)))
                if n_mature > 0
                else 0
            )
            if num_to_replace >= 1:
                mature_idx = [i for i in range(self.hidden_dim) if mature_mask[i]]
                mature_idx.sort(key=lambda i: (float(u_hat[i]), i))
                selected = tuple(mature_idx[:num_to_replace])
                self.replacement_accumulator -= float(len(selected))
                self._apply_replacement(
                    model=model,
                    optimizer=optimizer,
                    task_index=task_index,
                    selected=selected,
                    reason="cbp_lowest_mature_contribution_utility",
                    selection_scores={i: float(u_hat[i]) for i in selected},
                    utility_scores={i: float(u_hat[i]) for i in selected},
                    redundancy_scores={},
                    dormancy_scores={},
                )
                replacements_this_step = len(selected)

            if is_interval:
                self.evaluation_intervals_run += 1
                # Count replacements made inside the past interval [global_step - F + 1, global_step].
                low_step = self.global_step - self.config.eval_frequency + 1
                int_replaced = sum(
                    1
                    for ev in self.replacement_events
                    if low_step <= int(ev["global_step"]) <= self.global_step
                )
                self.interval_logs.append(
                    {
                        "experiment_id": self.experiment_id,
                        "arm": arm,
                        "global_step": int(self.global_step),
                        "task_index": int(task_index),
                        "window_samples": self.input_window.size,
                        "eligible_count": n_mature,
                        "replaced_count": int_replaced,
                        "accumulator_after": float(self.replacement_accumulator),
                        "layer_mean_activation": float(np.mean(self.mean_act)),
                        "mean_score": float(np.mean(u_hat)),
                        "min_score": float(np.min(u_hat)),
                        "max_score": float(np.max(u_hat)),
                        "note": "ok",
                    }
                )

        elif arm == "utility_redundancy" and is_interval:
            self.evaluation_intervals_run += 1
            acts = self._collect_window_activations(model, device)
            r_scores, is_const, _, undefined_pairs = compute_top_k_correlation_proxy(
                acts, top_k=self.config.top_k_correlations
            )
            u_hat = self._bias_corrected_utility()
            num_to_replace = (
                min(n_mature, int(math.floor(self.replacement_accumulator)))
                if n_mature > 0
                else 0
            )

            mature_idx = [i for i in range(self.hidden_dim) if mature_mask[i]]
            selected: tuple[int, ...] = ()
            p_map: dict[int, float] = {}
            if mature_idx:
                u_mat = np.array([u_hat[i] for i in mature_idx], dtype=np.float64)
                r_mat = np.array([r_scores[i] for i in mature_idx], dtype=np.float64)
                u_pct = rank_percentiles_01(u_mat)
                r_pct = rank_percentiles_01(r_mat)
                alpha = self.config.utility_weight_alpha
                p_vals = alpha * (1.0 - u_pct) + (1.0 - alpha) * r_pct
                p_map = {idx: float(pv) for idx, pv in zip(mature_idx, p_vals.tolist())}
                if num_to_replace >= 1:
                    ranked = sorted(
                        mature_idx,
                        key=lambda i: (-p_map[i], float(u_hat[i]), i),
                    )
                    selected = tuple(ranked[:num_to_replace])
                    self.replacement_accumulator -= float(len(selected))
                    self._apply_replacement(
                        model=model,
                        optimizer=optimizer,
                        task_index=task_index,
                        selected=selected,
                        reason="utility_plus_redundancy_composite_priority",
                        selection_scores={i: p_map[i] for i in selected},
                        utility_scores={i: float(u_hat[i]) for i in selected},
                        redundancy_scores={i: float(r_scores[i]) for i in selected},
                        dormancy_scores={},
                    )
                    replacements_this_step = len(selected)

            self.interval_logs.append(
                {
                    "experiment_id": self.experiment_id,
                    "arm": arm,
                    "global_step": int(self.global_step),
                    "task_index": int(task_index),
                    "window_samples": self.input_window.size,
                    "eligible_count": n_mature,
                    "replaced_count": len(selected),
                    "accumulator_after": float(self.replacement_accumulator),
                    "layer_mean_activation": float(np.mean(self.mean_act)),
                    "mean_score": float(np.mean(list(p_map.values()))) if p_map else 0.0,
                    "min_score": float(np.min(list(p_map.values()))) if p_map else 0.0,
                    "max_score": float(np.max(list(p_map.values()))) if p_map else 0.0,
                    "note": f"const={int(np.sum(is_const))};undef_pairs={undefined_pairs}",
                }
            )

        self.total_intervention_time_sec += time.perf_counter() - t0
        return replacements_this_step

    def state_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "config": self.config.to_serializable(),
            "experiment_id": self.experiment_id,
            "global_step": int(self.global_step),
            "evaluation_intervals_run": int(self.evaluation_intervals_run),
            "total_replacements": int(self.total_replacements),
            "replacements_per_task": {int(k): int(v) for k, v in self.replacements_per_task.items()},
            "replacements_per_neuron": self.replacements_per_neuron.copy(),
            "replacement_events": list(self.replacement_events),
            "interval_logs": list(self.interval_logs),
            "age": self.age.copy(),
            "mean_act": self.mean_act.copy(),
            "utility": self.utility.copy(),
            "replacement_accumulator": float(self.replacement_accumulator),
            "input_window": self.input_window.state_dict(),
            "total_intervention_time_sec": float(self.total_intervention_time_sec),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.global_step = int(state["global_step"])
        self.evaluation_intervals_run = int(state["evaluation_intervals_run"])
        self.total_replacements = int(state["total_replacements"])
        self.replacements_per_task = {
            int(k): int(v) for k, v in state["replacements_per_task"].items()
        }
        self.replacements_per_neuron = np.array(
            state["replacements_per_neuron"], dtype=np.int64, copy=True
        )
        self.replacement_events = list(state["replacement_events"])
        self.interval_logs = list(state["interval_logs"])
        self.age = np.array(state["age"], dtype=np.int64, copy=True)
        self.mean_act = np.array(state["mean_act"], dtype=np.float64, copy=True)
        self.utility = np.array(state["utility"], dtype=np.float64, copy=True)
        self.replacement_accumulator = float(state["replacement_accumulator"])
        self.input_window.load_state_dict(state["input_window"])
        self.total_intervention_time_sec = float(state["total_intervention_time_sec"])

    def accounting_summary(self) -> dict[str, Any]:
        """Return structured replacement accounting & turnover summary."""
        rate = (
            float(self.total_replacements) / float(self.global_step * self.hidden_dim)
            if self.global_step > 0
            else 0.0
        )
        return {
            "arm": self.config.arm,
            "global_steps": int(self.global_step),
            "evaluation_intervals_run": int(self.evaluation_intervals_run),
            "total_replacements": int(self.total_replacements),
            "mean_turnover_per_neuron": float(self.total_replacements) / float(self.hidden_dim),
            "effective_per_step_rate": float(rate),
            "final_accumulator": float(self.replacement_accumulator),
            "replacements_per_task": {str(k): int(v) for k, v in sorted(self.replacements_per_task.items())},
            "max_replacements_single_neuron": int(np.max(self.replacements_per_neuron)),
            "min_replacements_single_neuron": int(np.min(self.replacements_per_neuron)),
            "never_replaced_neuron_count": int(np.sum(self.replacements_per_neuron == 0)),
            "replacements_per_neuron": self.replacements_per_neuron.tolist(),
            "total_intervention_time_sec": float(self.total_intervention_time_sec),
        }


def _capture_rng_states() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "mps": (
            torch.mps.get_rng_state()
            if hasattr(torch, "mps")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch.mps, "get_rng_state")
            else None
        ),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return out


def _restore_rng_states(states: dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"])
    if states.get("mps") is not None and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(states["mps"])
    if states.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def _train_epoch_with_intervention(
    *,
    model: BaselineMLP,
    train_loader: torch.utils.data.DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    engine: OnlineInterventionEngine,
    task_index: int,
    device: torch.device,
) -> tuple[float, float, float, int]:
    """Train one epoch, capturing detached fc1 activations for online interventions."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    synchronize_device(device)
    start_time = time.perf_counter()

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        batch_size = int(labels.size(0))

        optimizer.zero_grad()
        if engine.config.arm == "vanilla":
            logits = model(images)
            hidden_detached = None
        else:
            flat = model.flatten(images)
            hidden = model.activation(model.fc1(flat))
            logits = model.fc2(hidden)
            hidden_detached = hidden.detach()

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        if engine.config.arm != "vanilla":
            assert hidden_detached is not None
            engine.after_step(
                model=model,
                optimizer=optimizer,
                batch_images=images,
                batch_hidden=hidden_detached,
                task_index=task_index,
                device=device,
            )

        total_loss += float(loss.detach().item()) * batch_size
        preds = logits.detach().argmax(dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size

    synchronize_device(device)
    duration_sec = time.perf_counter() - start_time
    if total_samples == 0:
        raise ValueError("train_loader produced 0 samples.")

    return (
        total_loss / total_samples,
        float(total_correct) / total_samples,
        duration_sec,
        total_samples,
    )


def _write_dict_rows_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return path


def run_online_intervention_experiment(
    task_sequence: TaskSequence,
    config: SequentialTrainingConfig,
    intervention_config: OnlineInterventionConfig,
    *,
    experiment_prefix: str = "milestone_18",
    resume_from_dir: Path | str | None = None,
    stop_after_stage: int | None = None,
) -> tuple[SequentialExperimentResult, OnlineInterventionEngine]:
    """Run (or resume) a full sequential continual-learning arm with online interventions.

    Supports saving full intervention + optimizer + RNG state after each stage in
    ``checkpoints/<experiment_id>/intervention_resume_state.pt`` so interrupted runs
    can resume without resetting utility trackers, ages, accumulators, or rolling windows.
    """
    init_seed = config.seed if config.model_init_seed is None else config.model_init_seed
    repro = set_seed(
        seed=init_seed,
        deterministic=config.deterministic,
        device=config.device,
    )
    device = resolve_device(repro.selected_device)

    first_task = task_sequence[0]
    input_dim = int(np.prod(first_task.image_shape))
    output_dim = int(first_task.num_classes)

    resuming = resume_from_dir is not None
    if resuming:
        run_ckpt_dir = Path(resume_from_dir)
        resume_file = run_ckpt_dir / "intervention_resume_state.pt"
        if not resume_file.exists():
            raise FileNotFoundError(f"Resume state not found at {resume_file}.")
        # Trusted local resume checkpoint contains numpy arrays and RNG tuples.
        saved_state = torch.load(resume_file, map_location="cpu", weights_only=False)
        experiment_id = str(saved_state["experiment_id"])
        timestamp_utc = str(saved_state["timestamp_utc"])
        git_commit = str(saved_state["git_commit"])
        run_results_dir = Path(saved_state["results_dir"])

        model = BaselineMLP(**saved_state["model_config"]).to(device)
        model.load_state_dict(saved_state["model_state_dict"])
        optimizer = create_optimizer(
            model, optimizer_name=config.optimizer_name, learning_rate=config.learning_rate
        )
        optimizer.load_state_dict(saved_state["optimizer_state_dict"])
        engine = OnlineInterventionEngine(
            hidden_dim=model.hidden_dim,
            config=intervention_config,
            experiment_id=experiment_id,
        )
        engine.load_state_dict(saved_state["engine_state"])

        stages: list[StageSummary] = list(saved_state["stages"])
        accuracy_matrix: list[list[float]] = list(saved_state["accuracy_matrix"])
        loss_matrix: list[list[float]] = list(saved_state["loss_matrix"])
        checkpoint_paths: list[str] = list(saved_state["checkpoint_paths"])
        start_stage_idx = int(saved_state["next_stage_index"])
        _restore_rng_states(saved_state["rng_states"])
    else:
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        git_commit = get_git_commit_hash()
        experiment_id = create_unique_experiment_id(
            prefix=f"{experiment_prefix}_{intervention_config.arm}",
            seed=config.seed,
            results_dir=config.results_dir,
            checkpoint_dir=config.checkpoint_dir,
        )
        run_results_dir = Path(config.results_dir) / experiment_id
        run_ckpt_dir = Path(config.checkpoint_dir) / experiment_id
        run_results_dir.mkdir(parents=True, exist_ok=True)
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)

        model = BaselineMLP(
            input_dim=input_dim, hidden_dim=config.hidden_dim, output_dim=output_dim
        ).to(device)
        if init_seed != config.seed:
            set_seed(seed=config.seed, deterministic=config.deterministic, device=device)

        optimizer = create_optimizer(
            model, optimizer_name=config.optimizer_name, learning_rate=config.learning_rate
        )
        engine = OnlineInterventionEngine(
            hidden_dim=model.hidden_dim,
            config=intervention_config,
            experiment_id=experiment_id,
        )
        stages = []
        accuracy_matrix = []
        loss_matrix = []
        checkpoint_paths = []
        start_stage_idx = 0

    criterion = nn.CrossEntropyLoss()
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
    overall_start = time.perf_counter()

    try:
        for stage_idx in range(start_stage_idx, len(task_sequence)):
            task = task_sequence[stage_idx]
            train_loader, current_test_loader = task_loaders[stage_idx]
            epoch_records: list[SequentialEpochRecord] = []

            for epoch in range(1, config.epochs_per_task + 1):
                online_loss, online_acc, train_sec, train_samples = (
                    _train_epoch_with_intervention(
                        model=model,
                        train_loader=train_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        engine=engine,
                        task_index=stage_idx,
                        device=device,
                    )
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
                relation = (
                    "past" if eval_idx < stage_idx else "current" if eval_idx == stage_idx else "future"
                )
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
                float(stage_train_samples) / stage_train_sec if stage_train_sec > 0.0 else 0.0
            )

            ckpt_file = run_ckpt_dir / f"task_{stage_idx:02d}_{task.task_id}.pt"
            stage_summary = StageSummary(
                stage_index=stage_idx,
                task_id=task.task_id,
                epochs=tuple(epoch_records),
                evaluations=tuple(eval_cells),
                current_task_accuracy=acc_row[stage_idx],
                seen_tasks_mean_accuracy=float(np.mean(seen_accs)),
                past_tasks_mean_accuracy=float(np.mean(past_accs)) if past_accs else None,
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

            # Persist full atomic resume state (optimizer, intervention trackers, RNG) after each stage.
            resume_tmp = run_ckpt_dir / "intervention_resume_state.tmp"
            torch.save(
                {
                    "experiment_id": experiment_id,
                    "timestamp_utc": timestamp_utc,
                    "git_commit": git_commit,
                    "results_dir": str(run_results_dir),
                    "model_config": model.get_config(),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "engine_state": engine.state_dict(),
                    "stages": stages,
                    "accuracy_matrix": accuracy_matrix,
                    "loss_matrix": loss_matrix,
                    "checkpoint_paths": checkpoint_paths,
                    "next_stage_index": stage_idx + 1,
                    "rng_states": _capture_rng_states(),
                },
                resume_tmp,
            )
            resume_tmp.replace(run_ckpt_dir / "intervention_resume_state.pt")
            if stop_after_stage is not None and stage_idx >= int(stop_after_stage):
                break

        total_elapsed_sec = time.perf_counter() - overall_start
        total_train_sec = sum(s.stage_train_time_sec for s in stages)
        total_eval_sec = sum(s.stage_eval_time_sec for s in stages)
        total_train_samples = sum(ep.train_samples for s in stages for ep in s.epochs)
        mean_throughput = (
            float(total_train_samples) / total_train_sec if total_train_sec > 0.0 else 0.0
        )

        num_completed = len(stages)
        forgetting = compute_forgetting_metrics(
            accuracy_matrix=[row[:num_completed] for row in accuracy_matrix],
            task_ids=task_sequence.task_ids[:num_completed],
        )
        run_status = "completed" if num_completed == len(task_sequence) else "stopped_early"
        result = SequentialExperimentResult(
            experiment_id=experiment_id,
            timestamp_utc=timestamp_utc,
            git_commit=git_commit,
            status=run_status,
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

        # Save standard raw/summary/accuracy CSV + M18 intervention event & interval accounting logs.
        raw_dict = result.to_raw_dict(
            config=config,
            model_config=model.get_config(),
            task_sequence_metadata=task_seq_meta,
            environment_info=env_info,
        )
        raw_dict["intervention_config"] = intervention_config.to_serializable()
        raw_dict["intervention_accounting"] = engine.accounting_summary()
        raw_dict["resumed"] = resuming
        _write_json(run_results_dir / "raw_metrics.json", raw_dict)

        sum_dict = result.to_summary_dict()
        sum_dict["intervention_config"] = intervention_config.to_serializable()
        sum_dict["intervention_accounting"] = engine.accounting_summary()
        _write_json(run_results_dir / "summary.json", sum_dict)

        _write_accuracy_matrix_csv(
            run_results_dir / "accuracy_matrix.csv", task_sequence.task_ids, accuracy_matrix
        )
        _write_dict_rows_csv(
            run_results_dir / "intervention_events.csv",
            [
                "experiment_id",
                "arm",
                "global_step",
                "task_index",
                "neuron_index",
                "selection_score",
                "utility_score",
                "redundancy_score",
                "dormancy_score",
                "age_before_replacement",
                "reason",
                "init_scheme",
                "optimizer_reset_detail",
            ],
            engine.replacement_events,
        )
        _write_dict_rows_csv(
            run_results_dir / "interval_accounting.csv",
            [
                "experiment_id",
                "arm",
                "global_step",
                "task_index",
                "window_samples",
                "eligible_count",
                "replaced_count",
                "accumulator_after",
                "layer_mean_activation",
                "mean_score",
                "min_score",
                "max_score",
                "note",
            ],
            engine.interval_logs,
        )
        return result, engine

    except Exception as exc:
        failed_elapsed = time.perf_counter() - overall_start
        _write_json(
            run_results_dir / "raw_metrics.json",
            {
                "experiment_id": experiment_id,
                "timestamp_utc": timestamp_utc,
                "git_commit": git_commit,
                "status": "failed",
                "error": repr(exc),
                "intervention_config": intervention_config.to_serializable(),
                "intervention_accounting": engine.accounting_summary(),
                "elapsed_before_failure_sec": float(failed_elapsed),
            },
        )
        raise
