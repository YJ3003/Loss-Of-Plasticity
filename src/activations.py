"""Activation functions implemented from scratch using NumPy."""

import numpy as np


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Compute the element-wise logistic sigmoid function.

    Formula:
        sigma(z) = 1 / (1 + exp(-z))

    Uses separate branches for non-negative and negative inputs to prevent
    floating-point overflow in ``np.exp`` without distorting values.

    Args:
        z: Scalar or NumPy-compatible array of pre-activation values.

    Returns:
        NumPy float64 array of the same shape as ``z`` with values in [0, 1]
        (strictly in (0, 1) for typical non-extreme inputs).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z_arr, dtype=np.float64)

    non_negative = z_arr >= 0
    negative = ~non_negative

    result[non_negative] = 1.0 / (1.0 + np.exp(-z_arr[non_negative]))
    exp_z = np.exp(z_arr[negative])
    result[negative] = exp_z / (1.0 + exp_z)
    return result
