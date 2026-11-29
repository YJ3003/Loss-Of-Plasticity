"""Architecture-independent neuron activation analysis utilities.

This module analyzes arbitrary 2D hidden activation matrices of shape
``(num_samples, num_hidden_neurons)`` without assuming a specific network width,
input dimension, output dimension, or training algorithm.

All metrics here are strictly descriptive. Neither activation frequency nor
pairwise similarity alone classifies neurons as dormant or redundant.
"""

from dataclasses import dataclass

import numpy as np

from src.network import TransparentMLP


@dataclass(frozen=True)
class NeuronActivationStats:
    """Descriptive per-neuron statistics computed across a batch of samples.

    Attributes:
        threshold: Threshold ``tau`` used to compute ``active_fraction``.
        mean: Per-neuron sample mean ``(1 / N) * sum(A[:, j])``, shape ``(H,)``.
        std: Per-neuron population standard deviation (``ddof=0``), shape ``(H,)``.
        min: Per-neuron minimum activation, shape ``(H,)``.
        max: Per-neuron maximum activation, shape ``(H,)``.
        active_fraction: Fraction of samples with ``A[:, j] > threshold``, shape ``(H,)``.
    """

    threshold: float
    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray
    active_fraction: np.ndarray

    def to_dict(self) -> dict[str, object]:
        """Return independent copies of all statistic arrays."""
        return {
            "threshold": self.threshold,
            "mean": self.mean.copy(),
            "std": self.std.copy(),
            "min": self.min.copy(),
            "max": self.max.copy(),
            "active_fraction": self.active_fraction.copy(),
        }

    def to_serializable(self) -> dict[str, object]:
        """Return JSON-friendly statistics for downstream visualization or logging."""
        return {
            "threshold": self.threshold,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "min": self.min.tolist(),
            "max": self.max.tolist(),
            "active_fraction": self.active_fraction.tolist(),
        }


@dataclass(frozen=True)
class NeuronAnalysisResult:
    """Complete descriptive analysis of a hidden-layer activation matrix.

    Attributes:
        activations: Independent copy of the ``(N, H)`` activation matrix.
        stats: Per-neuron descriptive statistics across ``N`` samples.
        cosine_similarity: Symmetric ``(H, H)`` pairwise cosine similarity matrix.
        pearson_correlation: Symmetric ``(H, H)`` pairwise Pearson correlation matrix.
        num_samples: Number of samples ``N``.
        num_hidden_neurons: Number of hidden neurons ``H``.
    """

    activations: np.ndarray
    stats: NeuronActivationStats
    cosine_similarity: np.ndarray
    pearson_correlation: np.ndarray
    num_samples: int
    num_hidden_neurons: int

    def to_dict(self) -> dict[str, object]:
        """Return independent copies of all arrays and metadata."""
        return {
            "num_samples": self.num_samples,
            "num_hidden_neurons": self.num_hidden_neurons,
            "activations": self.activations.copy(),
            "stats": self.stats.to_dict(),
            "cosine_similarity": self.cosine_similarity.copy(),
            "pearson_correlation": self.pearson_correlation.copy(),
        }

    def to_serializable(self) -> dict[str, object]:
        """Return JSON-friendly representation of all analysis outputs."""
        return {
            "num_samples": self.num_samples,
            "num_hidden_neurons": self.num_hidden_neurons,
            "activations": self.activations.tolist(),
            "stats": self.stats.to_serializable(),
            "cosine_similarity": self.cosine_similarity.tolist(),
            "pearson_correlation": self.pearson_correlation.tolist(),
        }


def _validate_activation_matrix(
    activations: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Validate and return an independent float64 copy of ``(N, H)`` activations."""
    arr = np.array(activations, dtype=np.float64, copy=True)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D activation matrix of shape (num_samples, num_hidden_neurons), "
            f"got {arr.ndim}D with shape {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"Activation matrix must be non-empty along both axes, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Activation matrix must contain only finite numerical values.")
    return arr


def _validate_threshold(threshold: float) -> float:
    """Validate that threshold is a finite real scalar (not bool)."""
    if isinstance(threshold, bool) or not np.isfinite(threshold):
        raise ValueError(f"threshold must be a finite scalar, got {threshold}.")
    return float(threshold)


def _pairwise_normalized_inner_product(
    matrix: np.ndarray,
    norms: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute a symmetric ``(H, H)`` normalized inner-product matrix safely.

    Entries where either neuron has ``valid_mask == False`` are set to ``NaN``.
    Valid diagonal entries are explicitly set to ``1.0``, valid off-diagonal
    entries are clipped to ``[-1.0, 1.0]``, and symmetry is enforced exactly.
    """
    num_neurons = matrix.shape[1]
    result = np.full((num_neurons, num_neurons), np.nan, dtype=np.float64)

    valid_pairs = np.outer(valid_mask, valid_mask)
    if not np.any(valid_pairs):
        return result

    gram = matrix.T @ matrix
    denom = np.outer(norms, norms)

    result[valid_pairs] = gram[valid_pairs] / denom[valid_pairs]
    result[valid_pairs] = np.clip(result[valid_pairs], -1.0, 1.0)

    # Symmetrize valid entries to eliminate any floating-point asymmetry.
    sym = 0.5 * (result + result.T)
    result[valid_pairs] = sym[valid_pairs]

    diag_idx = np.arange(num_neurons)
    result[diag_idx[valid_mask], diag_idx[valid_mask]] = 1.0
    result[diag_idx[~valid_mask], diag_idx[~valid_mask]] = np.nan
    return result


def compute_neuron_statistics(
    activations: np.ndarray | list[list[float]],
    threshold: float = 0.5,
) -> NeuronActivationStats:
    """Compute descriptive statistics for every hidden neuron across samples.

    Definitions for neuron ``j`` across ``N`` samples:
        - ``mean[j]``            = ``(1 / N) * sum(A[:, j])``
        - ``std[j]``             = ``sqrt((1 / N) * sum((A[:, j] - mean[j]) ** 2))`` (ddof=0)
        - ``min[j]``             = ``min_n A[n, j]``
        - ``max[j]``             = ``max_n A[n, j]``
        - ``active_fraction[j]`` = ``(1 / N) * sum(A[:, j] > threshold)``
    """
    A = _validate_activation_matrix(activations)
    thresh = _validate_threshold(threshold)

    mean = np.mean(A, axis=0)
    std = np.std(A, axis=0, ddof=0)
    # Guard constant columns against 1-ULP IEEE-754 rounding residuals in mean().
    is_constant = np.ptp(A, axis=0) == 0.0
    std[is_constant] = 0.0

    minimum = np.min(A, axis=0)
    maximum = np.max(A, axis=0)
    active_fraction = np.mean(A > thresh, axis=0, dtype=np.float64)

    return NeuronActivationStats(
        threshold=thresh,
        mean=mean,
        std=std,
        min=minimum,
        max=maximum,
        active_fraction=active_fraction,
    )


def compute_cosine_similarity_matrix(
    activations: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Compute the symmetric ``(H, H)`` pairwise cosine similarity matrix.

    For neurons ``i`` and ``j``:
        ``cos(i, j) = (a_i · a_j) / (||a_i||_2 * ||a_j||_2)``

    Zero-norm handling:
        If ``||a_i||_2 == 0`` or ``||a_j||_2 == 0``, cosine similarity is
        mathematically undefined and represented as ``NaN`` (including on the
        diagonal ``cos[i, i]`` for a zero vector). For all nonzero vectors,
        ``cos[i, i] == 1.0``.
    """
    A = _validate_activation_matrix(activations)
    norms = np.linalg.norm(A, axis=0)
    valid = norms > 0.0
    return _pairwise_normalized_inner_product(A, norms, valid)


def compute_pearson_correlation_matrix(
    activations: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Compute the symmetric ``(H, H)`` pairwise Pearson correlation matrix.

    For neurons ``i`` and ``j`` across ``N`` samples:
        ``r(i, j) = ((a_i - mu_i) · (a_j - mu_j)) / (||a_i - mu_i||_2 * ||a_j - mu_j||_2)``

    Constant-vector handling:
        Any constant neuron (zero variance across samples, including zero vectors
        or single-sample batches ``N == 1``) has undefined Pearson correlation and
        produces ``NaN`` across its entire row and column, including its diagonal.
        All non-constant neurons have diagonal ``r[i, i] == 1.0``.
    """
    A = _validate_activation_matrix(activations)
    is_constant = np.ptp(A, axis=0) == 0.0
    centered = A - np.mean(A, axis=0, keepdims=True)
    centered[:, is_constant] = 0.0

    centered_norms = np.linalg.norm(centered, axis=0)
    valid = (~is_constant) & (centered_norms > 0.0)
    return _pairwise_normalized_inner_product(centered, centered_norms, valid)


def analyze_activations(
    activations: np.ndarray | list[list[float]],
    threshold: float = 0.5,
) -> NeuronAnalysisResult:
    """Run full descriptive neuron-activity and pairwise-similarity analysis.

    Returns independent copies of all arrays and never modifies ``activations``.
    """
    A = _validate_activation_matrix(activations)
    stats = compute_neuron_statistics(A, threshold=threshold)
    cosine = compute_cosine_similarity_matrix(A)
    pearson = compute_pearson_correlation_matrix(A)

    return NeuronAnalysisResult(
        activations=A,
        stats=stats,
        cosine_similarity=cosine,
        pearson_correlation=pearson,
        num_samples=int(A.shape[0]),
        num_hidden_neurons=int(A.shape[1]),
    )


def analyze_mlp_activations(
    network: TransparentMLP,
    x: np.ndarray | list[float] | list[list[float]],
    threshold: float = 0.5,
) -> NeuronAnalysisResult:
    """Run ``network.forward(x)`` and analyze hidden-layer activations ``A1``.

    Does not modify the network's weights or biases.
    """
    trace = network.forward(x)
    return analyze_activations(trace.A1, threshold=threshold)
