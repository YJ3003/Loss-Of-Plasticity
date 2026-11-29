"""Neuron activity and representation diagnostics for the PyTorch research engine."""

from research.analysis.neuron_diagnostics import (
    DiagnosticConfig,
    LayerAggregateStats,
    NeuronMetricRecord,
    StageTaskDiagnostics,
    collect_hidden_activations,
    compute_neuron_diagnostics,
    evaluate_model_diagnostics_on_dataset,
    sample_diagnostic_indices,
    save_diagnostics_csv,
    save_diagnostics_summary_json,
)
from research.analysis.plasticity_metrics import (
    CurveComparisonMetrics,
    NormalizedCurveMetrics,
    PairedSeedComparisonStats,
    SeedAggregateStats,
    SubEpochStepPoint,
    compare_probe_curves,
    compute_curve_metrics,
    evaluate_sub_epoch_probe,
    summarize_across_seeds,
    summarize_paired_differences,
)

__all__ = [
    "CurveComparisonMetrics",
    "DiagnosticConfig",
    "LayerAggregateStats",
    "NeuronMetricRecord",
    "NormalizedCurveMetrics",
    "PairedSeedComparisonStats",
    "SeedAggregateStats",
    "StageTaskDiagnostics",
    "SubEpochStepPoint",
    "collect_hidden_activations",
    "compare_probe_curves",
    "compute_curve_metrics",
    "compute_neuron_diagnostics",
    "evaluate_model_diagnostics_on_dataset",
    "evaluate_sub_epoch_probe",
    "sample_diagnostic_indices",
    "save_diagnostics_csv",
    "save_diagnostics_summary_json",
    "summarize_across_seeds",
    "summarize_paired_differences",
]
