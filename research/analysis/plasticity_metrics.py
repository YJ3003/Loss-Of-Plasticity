"""Measurement framework and statistical utilities for operational plasticity.

Separates learning gain, learning speed, early-budget dynamics, normalized AUC,
final performance, and multi-seed paired summaries without collapsing distinct
phenomena into a single ad-hoc score.
"""

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from research.reproducibility import synchronize_device
from research.training.baseline import create_optimizer, evaluate_model
from research.training.plasticity_probe import ProbeEpochPoint


# Two-sided 95% Student-t critical values t_{0.975, df} for df = 1..30.
_T_CRIT_95: dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
    11: 2.2009851601,
    12: 2.1788128297,
    13: 2.1603686565,
    14: 2.1447866879,
    15: 2.1314495456,
    16: 2.1199052992,
    17: 2.1098155778,
    18: 2.1009220402,
    19: 2.0930240544,
    20: 2.0859634473,
    21: 2.0796138447,
    22: 2.0738730679,
    23: 2.0686576104,
    24: 2.0638985616,
    25: 2.0595385528,
    26: 2.0555294386,
    27: 2.0518305165,
    28: 2.0484071418,
    29: 2.0452296421,
    30: 2.0422724563,
}


def _t_critical_95(df: int) -> float:
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}.")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    return 1.9599639845  # Normal approximation for df > 30


@dataclass(frozen=True)
class NormalizedCurveMetrics:
    """Decomposed plasticity curve metrics for a single condition over budget ``0..B``.

    AUC Convention:
        ``auc_accuracy`` is the trapezoidal integral over epochs ``0..B`` divided
        by ``B``, yielding a normalized score in ``[0, 1]``. ``post_start_mean_accuracy``
        averages epochs ``1..B`` to isolate post-update learning from Epoch 0 priors.
    """

    condition: str
    budget_epochs: int
    initial_accuracy: float
    final_accuracy: float
    initial_loss: float
    final_loss: float
    learning_gain_acc: float
    learning_reduction_loss: float
    auc_accuracy: float
    post_start_mean_accuracy: float
    auc_loss: float
    epochs_to_thresholds: dict[str, int | None]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "budget_epochs": int(self.budget_epochs),
            "initial_accuracy": float(self.initial_accuracy),
            "final_accuracy": float(self.final_accuracy),
            "initial_loss": float(self.initial_loss),
            "final_loss": float(self.final_loss),
            "learning_gain_acc": float(self.learning_gain_acc),
            "learning_reduction_loss": float(self.learning_reduction_loss),
            "auc_accuracy": float(self.auc_accuracy),
            "post_start_mean_accuracy": float(self.post_start_mean_accuracy),
            "auc_loss": float(self.auc_loss),
            "epochs_to_thresholds": dict(self.epochs_to_thresholds),
        }


@dataclass(frozen=True)
class CurveComparisonMetrics:
    """Paired experienced vs. fresh-reference comparison at budget ``B``."""

    budget_epochs: int
    experienced: NormalizedCurveMetrics
    fresh_reference: NormalizedCurveMetrics
    initial_accuracy_gap_pp: float
    epoch_1_accuracy_gap_pp: float
    final_accuracy_gap_pp: float
    auc_accuracy_gap_pp: float
    post_start_mean_accuracy_gap_pp: float
    learning_gain_gap_pp: float
    final_loss_gap: float
    auc_loss_gap: float
    threshold_speed_diffs: dict[str, int | None]
    threshold_reach_status: dict[str, str]

    def to_serializable(self) -> dict[str, Any]:
        return {
            "budget_epochs": int(self.budget_epochs),
            "experienced": self.experienced.to_serializable(),
            "fresh_reference": self.fresh_reference.to_serializable(),
            "initial_accuracy_gap_pp": float(self.initial_accuracy_gap_pp),
            "epoch_1_accuracy_gap_pp": float(self.epoch_1_accuracy_gap_pp),
            "final_accuracy_gap_pp": float(self.final_accuracy_gap_pp),
            "auc_accuracy_gap_pp": float(self.auc_accuracy_gap_pp),
            "post_start_mean_accuracy_gap_pp": float(self.post_start_mean_accuracy_gap_pp),
            "learning_gain_gap_pp": float(self.learning_gain_gap_pp),
            "final_loss_gap": float(self.final_loss_gap),
            "auc_loss_gap": float(self.auc_loss_gap),
            "threshold_speed_diffs": dict(self.threshold_speed_diffs),
            "threshold_reach_status": dict(self.threshold_reach_status),
        }


@dataclass(frozen=True)
class SeedAggregateStats:
    """Descriptive summary across seeds (with explicit small-n CI caveat)."""

    n: int
    mean: float
    std: float | None
    sem: float | None
    ci95_half_width: float | None
    ci95_lower: float | None
    ci95_upper: float | None
    min: float
    max: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "mean": float(self.mean),
            "std": None if self.std is None else float(self.std),
            "sem": None if self.sem is None else float(self.sem),
            "ci95_half_width": (
                None if self.ci95_half_width is None else float(self.ci95_half_width)
            ),
            "ci95_lower": None if self.ci95_lower is None else float(self.ci95_lower),
            "ci95_upper": None if self.ci95_upper is None else float(self.ci95_upper),
            "min": float(self.min),
            "max": float(self.max),
        }


@dataclass(frozen=True)
class PairedSeedComparisonStats:
    """Paired experienced minus fresh statistics across matched seeds."""

    n: int
    experienced_stats: SeedAggregateStats
    fresh_stats: SeedAggregateStats
    diff_stats: SeedAggregateStats
    paired_t_statistic: float | None
    exploratory_only_note: str

    def to_serializable(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "experienced": self.experienced_stats.to_serializable(),
            "fresh_reference": self.fresh_stats.to_serializable(),
            "paired_diff_exp_minus_fresh": self.diff_stats.to_serializable(),
            "paired_t_statistic": (
                None if self.paired_t_statistic is None else float(self.paired_t_statistic)
            ),
            "exploratory_only_note": self.exploratory_only_note,
        }


@dataclass(frozen=True)
class SubEpochStepPoint:
    """Evaluation snapshot captured at mini-batch ``step`` within Epoch 1."""

    step: int
    samples_seen: int
    test_loss: float
    test_accuracy: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "samples_seen": int(self.samples_seen),
            "test_loss": float(self.test_loss),
            "test_accuracy": float(self.test_accuracy),
        }


def _validate_epoch_sequence(
    points: list[ProbeEpochPoint] | tuple[ProbeEpochPoint, ...],
    max_epoch: int | None,
) -> list[ProbeEpochPoint]:
    if not points:
        raise ValueError("epoch_points must not be empty.")
    ordered = sorted(points, key=lambda p: p.epoch)
    expected_epochs = list(range(len(ordered)))
    actual_epochs = [p.epoch for p in ordered]
    if actual_epochs != expected_epochs:
        raise ValueError(
            f"Expected contiguous epochs 0..{len(ordered) - 1}, got {actual_epochs}."
        )
    max_available = len(ordered) - 1
    if max_available < 1:
        raise ValueError("At least epoch 0 and epoch 1 are required for curve metrics.")

    if max_epoch is None:
        return ordered
    if isinstance(max_epoch, bool) or not isinstance(max_epoch, int) or not (1 <= max_epoch <= max_available):
        raise ValueError(
            f"max_epoch must be in [1, {max_available}], got {max_epoch!r}."
        )
    return ordered[: max_epoch + 1]


def compute_curve_metrics(
    epoch_points: list[ProbeEpochPoint] | tuple[ProbeEpochPoint, ...],
    *,
    condition: str = "unknown",
    thresholds: tuple[float, ...] = (0.90, 0.95, 0.97),
    max_epoch: int | None = None,
) -> NormalizedCurveMetrics:
    """Compute normalized AUC, gain, post-start mean, and threshold metrics over ``0..B``."""
    for thr in thresholds:
        if isinstance(thr, bool) or not np.isfinite(thr) or not (0.0 < thr <= 1.0):
            raise ValueError(f"Threshold must lie in (0, 1], got {thr!r}.")

    sliced = _validate_epoch_sequence(epoch_points, max_epoch=max_epoch)
    budget = len(sliced) - 1
    accs = np.array([p.test_accuracy for p in sliced], dtype=np.float64)
    losses = np.array([p.test_loss for p in sliced], dtype=np.float64)

    auc_acc = float(np.trapezoid(accs, dx=1.0) / float(budget))
    auc_loss = float(np.trapezoid(losses, dx=1.0) / float(budget))
    post_start_mean = float(np.mean(accs[1:]))

    thr_map: dict[str, int | None] = {}
    for thr in thresholds:
        key = f"{thr:g}"
        reached: int | None = None
        for pt in sliced:
            if pt.test_accuracy >= thr:
                reached = int(pt.epoch)
                break
        thr_map[key] = reached

    return NormalizedCurveMetrics(
        condition=condition,
        budget_epochs=budget,
        initial_accuracy=float(accs[0]),
        final_accuracy=float(accs[-1]),
        initial_loss=float(losses[0]),
        final_loss=float(losses[-1]),
        learning_gain_acc=float(accs[-1] - accs[0]),
        learning_reduction_loss=float(losses[0] - losses[-1]),
        auc_accuracy=auc_acc,
        post_start_mean_accuracy=post_start_mean,
        auc_loss=auc_loss,
        epochs_to_thresholds=thr_map,
    )


def compare_probe_curves(
    exp_points: list[ProbeEpochPoint] | tuple[ProbeEpochPoint, ...],
    fresh_points: list[ProbeEpochPoint] | tuple[ProbeEpochPoint, ...],
    *,
    thresholds: tuple[float, ...] = (0.90, 0.95, 0.97),
    max_epoch: int | None = None,
) -> CurveComparisonMetrics:
    """Compare experienced vs. fresh curves at a specific epoch budget ``B``."""
    exp_m = compute_curve_metrics(
        exp_points, condition="experienced", thresholds=thresholds, max_epoch=max_epoch
    )
    fresh_m = compute_curve_metrics(
        fresh_points, condition="fresh_reference", thresholds=thresholds, max_epoch=max_epoch
    )
    if exp_m.budget_epochs != fresh_m.budget_epochs:
        raise ValueError("Experienced and fresh curves must share the same budget.")

    exp_ep1 = _validate_epoch_sequence(exp_points, max_epoch=max_epoch)[1].test_accuracy
    fresh_ep1 = _validate_epoch_sequence(fresh_points, max_epoch=max_epoch)[1].test_accuracy

    speed_diffs: dict[str, int | None] = {}
    reach_status: dict[str, str] = {}
    for thr in thresholds:
        key = f"{thr:g}"
        e_ep = exp_m.epochs_to_thresholds[key]
        f_ep = fresh_m.epochs_to_thresholds[key]
        if e_ep is not None and f_ep is not None:
            speed_diffs[key] = int(e_ep - f_ep)
            reach_status[key] = "both_reached"
        elif e_ep is not None:
            speed_diffs[key] = None
            reach_status[key] = "exp_only"
        elif f_ep is not None:
            speed_diffs[key] = None
            reach_status[key] = "fresh_only"
        else:
            speed_diffs[key] = None
            reach_status[key] = "neither_reached"

    return CurveComparisonMetrics(
        budget_epochs=exp_m.budget_epochs,
        experienced=exp_m,
        fresh_reference=fresh_m,
        initial_accuracy_gap_pp=100.0 * (exp_m.initial_accuracy - fresh_m.initial_accuracy),
        epoch_1_accuracy_gap_pp=100.0 * (exp_ep1 - fresh_ep1),
        final_accuracy_gap_pp=100.0 * (exp_m.final_accuracy - fresh_m.final_accuracy),
        auc_accuracy_gap_pp=100.0 * (exp_m.auc_accuracy - fresh_m.auc_accuracy),
        post_start_mean_accuracy_gap_pp=100.0 * (
            exp_m.post_start_mean_accuracy - fresh_m.post_start_mean_accuracy
        ),
        learning_gain_gap_pp=100.0 * (exp_m.learning_gain_acc - fresh_m.learning_gain_acc),
        final_loss_gap=exp_m.final_loss - fresh_m.final_loss,
        auc_loss_gap=exp_m.auc_loss - fresh_m.auc_loss,
        threshold_speed_diffs=speed_diffs,
        threshold_reach_status=reach_status,
    )


def summarize_across_seeds(values: list[float] | tuple[float, ...] | np.ndarray) -> SeedAggregateStats:
    """Compute descriptive mean, sample std, SEM, and 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("values must be a non-empty 1D array of finite numbers.")

    n = int(arr.size)
    mean = float(np.mean(arr))
    minimum = float(np.min(arr))
    maximum = float(np.max(arr))

    if n < 2:
        return SeedAggregateStats(
            n=n,
            mean=mean,
            std=None,
            sem=None,
            ci95_half_width=None,
            ci95_lower=None,
            ci95_upper=None,
            min=minimum,
            max=maximum,
        )

    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(n)
    half_width = _t_critical_95(n - 1) * sem
    return SeedAggregateStats(
        n=n,
        mean=mean,
        std=std,
        sem=sem,
        ci95_half_width=half_width,
        ci95_lower=mean - half_width,
        ci95_upper=mean + half_width,
        min=minimum,
        max=maximum,
    )


def summarize_paired_differences(
    exp_values: list[float] | tuple[float, ...] | np.ndarray,
    fresh_values: list[float] | tuple[float, ...] | np.ndarray,
) -> PairedSeedComparisonStats:
    """Summarize paired ``experienced - fresh`` metrics across matched seeds."""
    exp_arr = np.asarray(exp_values, dtype=np.float64)
    fresh_arr = np.asarray(fresh_values, dtype=np.float64)
    if exp_arr.shape != fresh_arr.shape or exp_arr.ndim != 1 or exp_arr.size == 0:
        raise ValueError("exp_values and fresh_values must be matching non-empty 1D arrays.")

    diff_arr = exp_arr - fresh_arr
    exp_stats = summarize_across_seeds(exp_arr)
    fresh_stats = summarize_across_seeds(fresh_arr)
    diff_stats = summarize_across_seeds(diff_arr)

    paired_t: float | None = None
    if diff_stats.n >= 2 and diff_stats.sem is not None and diff_stats.sem > 0.0:
        paired_t = diff_stats.mean / diff_stats.sem

    note = (
        "Exploratory small-sample summary (n < 5); do not claim statistical significance."
        if diff_stats.n < 5
        else "Descriptive paired summary across seeds; interpret alongside effect sizes."
    )
    return PairedSeedComparisonStats(
        n=diff_stats.n,
        experienced_stats=exp_stats,
        fresh_stats=fresh_stats,
        diff_stats=diff_stats,
        paired_t_statistic=paired_t,
        exploratory_only_note=note,
    )


def evaluate_sub_epoch_probe(
    model: nn.Module,
    probe_train_loader: DataLoader[Any],
    probe_test_loader: DataLoader[Any],
    *,
    learning_rate: float,
    eval_steps: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 938),
    device: torch.device,
    optimizer_name: str = "sgd",
) -> tuple[list[SubEpochStepPoint], float]:
    """Train for 1 epoch on ``probe_train_loader`` and measure sub-epoch test steps."""
    if not eval_steps or any(s < 0 for s in eval_steps):
        raise ValueError(f"eval_steps must contain non-negative integers, got {eval_steps!r}.")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
    )
    step_targets = set(eval_steps)

    points: list[SubEpochStepPoint] = []
    start = time.perf_counter()

    if 0 in step_targets:
        loss0, acc0, _, _ = evaluate_model(model, probe_test_loader, criterion, device)
        points.append(SubEpochStepPoint(step=0, samples_seen=0, test_loss=loss0, test_accuracy=acc0))

    samples_seen = 0
    step_idx = 0
    for images, labels in probe_train_loader:
        model.train()
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        step_idx += 1
        samples_seen += int(labels.size(0))

        if step_idx in step_targets:
            ev_loss, ev_acc, _, _ = evaluate_model(model, probe_test_loader, criterion, device)
            points.append(
                SubEpochStepPoint(
                    step=step_idx,
                    samples_seen=samples_seen,
                    test_loss=ev_loss,
                    test_accuracy=ev_acc,
                )
            )

    # Ensure final end-of-epoch point is always captured if total batches differed from max step.
    if not any(p.step == step_idx for p in points):
        ev_loss, ev_acc, _, _ = evaluate_model(model, probe_test_loader, criterion, device)
        points.append(
            SubEpochStepPoint(
                step=step_idx,
                samples_seen=samples_seen,
                test_loss=ev_loss,
                test_accuracy=ev_acc,
            )
        )

    synchronize_device(device)
    return points, time.perf_counter() - start
