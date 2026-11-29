"""Loss functions implemented from scratch using NumPy.

These functions are completely independent of the neural network model class.
They take target labels and predicted values/probabilities and return scalar
loss values measuring prediction error.
"""

import numpy as np


def _validate_loss_inputs(
    y_true: np.ndarray | list[float] | list[list[float]] | float,
    y_pred: np.ndarray | list[float] | list[list[float]] | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert ``y_true`` and ``y_pred`` to matching float64 arrays."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true_arr.shape}, "
            f"but y_pred has shape {y_pred_arr.shape}."
        )

    if y_true_arr.size == 0:
        raise ValueError("Loss inputs must not be empty.")

    if not np.all(np.isfinite(y_true_arr)) or not np.all(np.isfinite(y_pred_arr)):
        raise ValueError("Loss inputs must contain only finite numerical values.")

    return y_true_arr, y_pred_arr


def mean_squared_error(
    y_true: np.ndarray | list[float] | list[list[float]] | float,
    y_pred: np.ndarray | list[float] | list[list[float]] | float,
) -> float:
    """Compute Mean Squared Error (MSE) between targets and predictions.

    Formula:
        MSE = (1 / N) * sum((y_true - y_pred) ** 2)

    Args:
        y_true: Ground-truth target values.
        y_pred: Model predictions with the exact same shape as ``y_true``.

    Returns:
        Scalar mean squared error as a Python ``float``.
    """
    y_true_arr, y_pred_arr = _validate_loss_inputs(y_true, y_pred)
    squared_errors = (y_true_arr - y_pred_arr) ** 2
    return float(np.mean(squared_errors))


def binary_cross_entropy(
    y_true: np.ndarray | list[float] | list[list[float]] | float,
    y_pred: np.ndarray | list[float] | list[list[float]] | float,
    eps: float = 1e-12,
) -> float:
    """Compute Binary Cross-Entropy (BCE) with safe probability clipping.

    Formula:
        p = clip(y_pred, eps, 1 - eps)
        BCE = -(1 / N) * sum(y_true * log(p) + (1 - y_true) * log(1 - p))

    Args:
        y_true: Ground-truth binary labels (in ``[0, 1]``).
        y_pred: Predicted probabilities with the exact same shape as ``y_true``.
        eps: Small constant used to clip ``y_pred`` into ``[eps, 1 - eps]``
            so ``log(0)`` cannot occur. Must satisfy ``0 < eps < 0.5``.

    Returns:
        Scalar binary cross-entropy loss as a Python ``float``.
    """
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must satisfy 0 < eps < 0.5, got {eps}.")

    y_true_arr, y_pred_arr = _validate_loss_inputs(y_true, y_pred)

    if np.any((y_true_arr < 0.0) | (y_true_arr > 1.0)):
        raise ValueError("y_true values for binary cross-entropy must lie in [0, 1].")

    p_pos = np.clip(y_pred_arr, eps, 1.0 - eps)
    p_neg = np.clip(1.0 - y_pred_arr, eps, 1.0 - eps)
    per_sample_bce = -(
        y_true_arr * np.log(p_pos)
        + (1.0 - y_true_arr) * np.log(p_neg)
    )
    return float(np.mean(per_sample_bce))
