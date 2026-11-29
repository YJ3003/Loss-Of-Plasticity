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


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return float(bt * _betacf(a, b, x) / a)
    return float(1.0 - bt * _betacf(b, a, 1.0 - x) / b)


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Compute exact two-sided p-value for a Student-t statistic."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}.")
    if not math.isfinite(t_stat):
        return 0.0 if math.isinf(t_stat) else math.nan
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    return float(max(0.0, min(1.0, _regularized_incomplete_beta(0.5 * df, 0.5, x))))


@dataclass(frozen=True)
class ExactSignFlipResult:
    """Exact two-sided paired sign-flip permutation test across all 2^n flips."""

    n: int
    observed_mean: float
    total_assignments: int
    extreme_count: int
    two_sided_pvalue: float

    def to_serializable(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "observed_mean": float(self.observed_mean),
            "total_assignments": int(self.total_assignments),
            "extreme_count": int(self.extreme_count),
            "two_sided_pvalue": float(self.two_sided_pvalue),
        }


def exact_paired_sign_flip_test(
    diffs: list[float] | tuple[float, ...] | np.ndarray,
) -> ExactSignFlipResult:
    """Exact finite-sample randomization test over all ``2^n`` paired sign flips."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("diffs must be a non-empty 1D array of finite numbers.")
    n = int(arr.size)
    if n > 12:
        raise ValueError(f"Exact sign-flip test capped at n <= 12, got n={n}.")

    obs_abs = abs(float(np.mean(arr)))
    total = 1 << n
    extreme = 0
    for mask in range(total):
        signs = np.array([1.0 if (mask >> idx) & 1 else -1.0 for idx in range(n)], dtype=np.float64)
        flip_mean_abs = abs(float(np.mean(arr * signs)))
        if flip_mean_abs >= obs_abs - 1e-12:
            extreme += 1

    return ExactSignFlipResult(
        n=n,
        observed_mean=float(np.mean(arr)),
        total_assignments=total,
        extreme_count=extreme,
        two_sided_pvalue=float(extreme) / float(total),
    )


@dataclass(frozen=True)
class BootstrapCIResult:
    """Deterministic percentile bootstrap interval (sensitivity check only)."""

    n: int
    n_resamples: int
    seed: int
    observed_mean: float
    ci95_lower: float
    ci95_upper: float
    note: str

    def to_serializable(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "n_resamples": int(self.n_resamples),
            "seed": int(self.seed),
            "observed_mean": float(self.observed_mean),
            "ci95_lower": float(self.ci95_lower),
            "ci95_upper": float(self.ci95_upper),
            "note": self.note,
        }


def deterministic_bootstrap_mean_ci(
    values: list[float] | tuple[float, ...] | np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 14999,
) -> BootstrapCIResult:
    """Compute a seeded percentile bootstrap 95% CI as a small-sample sensitivity check."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("values must be a non-empty 1D array of finite numbers.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return BootstrapCIResult(
        n=int(arr.size),
        n_resamples=int(n_resamples),
        seed=int(seed),
        observed_mean=float(np.mean(arr)),
        ci95_lower=lo,
        ci95_upper=hi,
        note=(
            "Percentile bootstrap sensitivity check; does not increase effective sample size "
            f"(actual n={arr.size})."
        ),
    )


@dataclass(frozen=True)
class ConfirmatoryPairedAnalysis:
    """Full replicate-level parametric, nonparametric, and robustness summary."""

    n: int
    replicate_diffs: tuple[float, ...]
    experienced_stats: SeedAggregateStats
    fresh_stats: SeedAggregateStats
    diff_stats: SeedAggregateStats
    median_diff: float
    iqr_diff: float
    cohens_dz: float | None
    paired_t_statistic: float | None
    paired_t_pvalue: float | None
    sign_flip_test: ExactSignFlipResult | None
    bootstrap_ci: BootstrapCIResult
    negative_count: int
    positive_count: int
    zero_count: int
    leave_one_out_mean_min: float | None
    leave_one_out_mean_max: float | None

    def to_serializable(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "replicate_diffs": [float(v) for v in self.replicate_diffs],
            "experienced": self.experienced_stats.to_serializable(),
            "fresh_reference": self.fresh_stats.to_serializable(),
            "paired_diff": self.diff_stats.to_serializable(),
            "median_diff": float(self.median_diff),
            "iqr_diff": float(self.iqr_diff),
            "cohens_dz": None if self.cohens_dz is None else float(self.cohens_dz),
            "paired_t_statistic": (
                None if self.paired_t_statistic is None else float(self.paired_t_statistic)
            ),
            "paired_t_pvalue": (
                None if self.paired_t_pvalue is None else float(self.paired_t_pvalue)
            ),
            "sign_flip_test": (
                None if self.sign_flip_test is None else self.sign_flip_test.to_serializable()
            ),
            "bootstrap_ci": self.bootstrap_ci.to_serializable(),
            "negative_count": int(self.negative_count),
            "positive_count": int(self.positive_count),
            "zero_count": int(self.zero_count),
            "leave_one_out_mean_min": (
                None if self.leave_one_out_mean_min is None else float(self.leave_one_out_mean_min)
            ),
            "leave_one_out_mean_max": (
                None if self.leave_one_out_mean_max is None else float(self.leave_one_out_mean_max)
            ),
        }


def run_confirmatory_paired_analysis(
    exp_values: list[float] | tuple[float, ...] | np.ndarray,
    fresh_values: list[float] | tuple[float, ...] | np.ndarray,
    *,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 14999,
) -> ConfirmatoryPairedAnalysis:
    """Compute full replicate-level parametric and nonparametric paired statistics."""
    paired = summarize_paired_differences(exp_values, fresh_values)
    diffs = np.asarray(exp_values, dtype=np.float64) - np.asarray(fresh_values, dtype=np.float64)
    n = int(diffs.size)

    median_d = float(np.median(diffs))
    iqr_d = float(np.percentile(diffs, 75) - np.percentile(diffs, 25))
    cohens_dz: float | None = None
    if paired.diff_stats.std is not None and paired.diff_stats.std > 0.0:
        cohens_dz = paired.diff_stats.mean / paired.diff_stats.std

    t_pval: float | None = None
    if paired.paired_t_statistic is not None and n >= 2:
        t_pval = student_t_two_sided_pvalue(paired.paired_t_statistic, df=n - 1)

    sign_res = exact_paired_sign_flip_test(diffs) if n <= 12 else None
    boot_res = deterministic_bootstrap_mean_ci(
        diffs, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )

    if n >= 2:
        loo_means = [float(np.mean(np.delete(diffs, i))) for i in range(n)]
        loo_min: float | None = min(loo_means)
        loo_max: float | None = max(loo_means)
    else:
        loo_min = None
        loo_max = None

    return ConfirmatoryPairedAnalysis(
        n=n,
        replicate_diffs=tuple(float(v) for v in diffs.tolist()),
        experienced_stats=paired.experienced_stats,
        fresh_stats=paired.fresh_stats,
        diff_stats=paired.diff_stats,
        median_diff=median_d,
        iqr_diff=iqr_d,
        cohens_dz=cohens_dz,
        paired_t_statistic=paired.paired_t_statistic,
        paired_t_pvalue=t_pval,
        sign_flip_test=sign_res,
        bootstrap_ci=boot_res,
        negative_count=int(np.sum(diffs < 0.0)),
        positive_count=int(np.sum(diffs > 0.0)),
        zero_count=int(np.sum(diffs == 0.0)),
        leave_one_out_mean_min=loo_min,
        leave_one_out_mean_max=loo_max,
    )


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Assign average ranks (1..n) with exact tie handling."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    i = 0
    while i < arr.size:
        j = i
        while j + 1 < arr.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_pearson_and_spearman(
    x: list[float] | tuple[float, ...] | np.ndarray,
    y: list[float] | tuple[float, ...] | np.ndarray,
) -> dict[str, float | int | None]:
    """Compute replicate-level Pearson r and Spearman rho with t-based p-values."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1 or x_arr.size < 3:
        raise ValueError("x and y must be matching 1D arrays of length >= 3.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must contain only finite values.")

    def _corr_pair(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
        ac = a - np.mean(a)
        bc = b - np.mean(b)
        denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
        if denom <= 0.0:
            return None, None
        r = float(np.clip(np.dot(ac, bc) / denom, -1.0, 1.0))
        if abs(r) >= 1.0 - 1e-15:
            return r, 0.0
        df = a.size - 2
        t_val = r * math.sqrt(df / (1.0 - r * r))
        return r, student_t_two_sided_pvalue(t_val, df=df)

    pr, pr_p = _corr_pair(x_arr, y_arr)
    sr, sr_p = _corr_pair(_average_ranks(x_arr), _average_ranks(y_arr))
    return {
        "n": int(x_arr.size),
        "pearson_r": pr,
        "pearson_pvalue": pr_p,
        "spearman_rho": sr,
        "spearman_pvalue": sr_p,
    }
