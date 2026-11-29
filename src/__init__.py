"""Core modules for the neuron redundancy and plasticity research engine."""

from src.activations import sigmoid
from src.backpropagation import (
    GradientCheckEntry,
    GradientCheckReport,
    Gradients,
    backpropagate,
    compare_gradients,
    numerical_gradient_check,
)
from src.losses import binary_cross_entropy, mean_squared_error
from src.network import ForwardPass, TransparentMLP
from src.neuron_analysis import (
    NeuronActivationStats,
    NeuronAnalysisResult,
    analyze_activations,
    analyze_mlp_activations,
    compute_cosine_similarity_matrix,
    compute_neuron_statistics,
    compute_pearson_correlation_matrix,
)
from src.optimizers import GradientDescentOptimizer
from src.training import (
    EpochMetrics,
    ParameterSnapshot,
    TrainingHistory,
    compute_binary_accuracy,
    predict_binary,
    train,
)

__all__ = [
    "EpochMetrics",
    "ForwardPass",
    "GradientCheckEntry",
    "GradientCheckReport",
    "GradientDescentOptimizer",
    "Gradients",
    "NeuronActivationStats",
    "NeuronAnalysisResult",
    "ParameterSnapshot",
    "TrainingHistory",
    "TransparentMLP",
    "analyze_activations",
    "analyze_mlp_activations",
    "backpropagate",
    "binary_cross_entropy",
    "compare_gradients",
    "compute_binary_accuracy",
    "compute_cosine_similarity_matrix",
    "compute_neuron_statistics",
    "compute_pearson_correlation_matrix",
    "mean_squared_error",
    "numerical_gradient_check",
    "predict_binary",
    "sigmoid",
    "train",
]
