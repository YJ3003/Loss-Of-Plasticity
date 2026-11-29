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

__all__ = [
    "DiagnosticConfig",
    "LayerAggregateStats",
    "NeuronMetricRecord",
    "StageTaskDiagnostics",
    "collect_hidden_activations",
    "compute_neuron_diagnostics",
    "evaluate_model_diagnostics_on_dataset",
    "sample_diagnostic_indices",
    "save_diagnostics_csv",
    "save_diagnostics_summary_json",
]
