"""Milestone 5 demonstration: mathematical properties of neuron analysis tools.

This script uses manually constructed activation matrices to demonstrate how
per-neuron statistics, cosine similarity, and Pearson correlation behave on
identical, opposite, magnitude/offset-shifted, zero, and constant vectors.
It is a mathematical verification demo, not an empirical redundancy study.
"""

import numpy as np

from src.neuron_analysis import NeuronAnalysisResult, analyze_activations


def _format_matrix(matrix: np.ndarray, labels: list[str]) -> str:
    """Format an H x H similarity/correlation matrix with column/row labels."""
    header = "              " + "  ".join(f"{lbl:>10}" for lbl in labels)
    rows = [header]
    for i, row_label in enumerate(labels):
        vals = "  ".join(
            f"{matrix[i, j]:+10.4f}" if np.isfinite(matrix[i, j]) else f"{'NaN':>10}"
            for j in range(matrix.shape[1])
        )
        rows.append(f"  {row_label:<12}{vals}")
    return "\n".join(rows)


def _print_case(title: str, result: NeuronAnalysisResult, labels: list[str]) -> None:
    """Print activation matrix, per-neuron statistics, and similarity matrices."""
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"Shape: ({result.num_samples} samples, {result.num_hidden_neurons} neurons)")
    print("Activation Matrix (rows=samples, cols=neurons):")
    print(np.array2string(result.activations, precision=4, suppress_small=True))
    print()
    print(f"Per-Neuron Statistics (threshold = {result.stats.threshold}):")
    print("  Neuron        Mean       Std       Min       Max   Frac(>thr)")
    print("  " + "-" * 62)
    for j, lbl in enumerate(labels):
        print(
            f"  {lbl:<10}  {result.stats.mean[j]:>8.4f}  {result.stats.std[j]:>8.4f}  "
            f"{result.stats.min[j]:>8.4f}  {result.stats.max[j]:>8.4f}  "
            f"{result.stats.active_fraction[j]:>10.4f}"
        )
    print()
    print("Cosine Similarity Matrix:")
    print(_format_matrix(result.cosine_similarity, labels))
    print()
    print("Pearson Correlation Matrix:")
    print(_format_matrix(result.pearson_correlation, labels))
    print()


def run_milestone_05() -> None:
    """Demonstrate neuron-analysis metrics on manually constructed matrices."""
    # Case A: Identical, Opposite, and Magnitude/Offset differences (4 samples x 4 neurons)
    A_patterns = np.array(
        [
            [0.2, 0.2, 0.8, 1.2],
            [0.4, 0.4, 0.6, 1.4],
            [0.6, 0.6, 0.4, 1.6],
            [0.8, 0.8, 0.2, 1.8],
        ],
        dtype=np.float64,
    )
    labels_a = ["n0_base", "n1_ident", "n2_oppos", "n3_shift"]
    result_a = analyze_activations(A_patterns, threshold=0.5)
    _print_case(
        "CASE 1: IDENTICAL, OPPOSITE, AND SHIFTED MAGNITUDE PATTERNS",
        result_a,
        labels_a,
    )

    # Case B: Zero vector and constant vector edge cases (4 samples x 3 neurons)
    A_edge = np.array(
        [
            [0.2, 0.0, 0.7],
            [0.4, 0.0, 0.7],
            [0.6, 0.0, 0.7],
            [0.8, 0.0, 0.7],
        ],
        dtype=np.float64,
    )
    labels_b = ["n0_active", "n1_zero", "n2_const"]
    result_b = analyze_activations(A_edge, threshold=0.5)
    _print_case(
        "CASE 2: ZERO-NORM AND CONSTANT-VECTOR EDGE CASES (UNDEFINED CORRELATIONS)",
        result_b,
        labels_b,
    )


if __name__ == "__main__":
    run_milestone_05()
