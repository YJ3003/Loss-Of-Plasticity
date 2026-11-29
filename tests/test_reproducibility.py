"""Unit tests for Milestone 6: reproducibility and device fallback utilities."""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from research.reproducibility import (
    ReproducibilityState,
    get_device_info,
    make_torch_generator,
    resolve_device,
    set_seed,
)


class TestReproducibility(unittest.TestCase):
    """Verify cross-library seeding, CPU fallback, and validation."""

    def test_set_seed_reproduces_python_numpy_and_torch(self) -> None:
        state_a = set_seed(seed=123, deterministic=True, device="cpu")
        py_a = [random.random() for _ in range(4)]
        np_a = np.random.rand(4)
        th_a = torch.rand(4)

        state_b = set_seed(seed=123, deterministic=True, device="cpu")
        py_b = [random.random() for _ in range(4)]
        np_b = np.random.rand(4)
        th_b = torch.rand(4)

        self.assertIsInstance(state_a, ReproducibilityState)
        self.assertEqual(state_a, state_b)
        self.assertEqual(py_a, py_b)
        np.testing.assert_array_equal(np_a, np_b)
        self.assertTrue(torch.equal(th_a, th_b))

    def test_different_seeds_produce_different_draws(self) -> None:
        set_seed(seed=1, device="cpu")
        th_1 = torch.rand(4)
        set_seed(seed=2, device="cpu")
        th_2 = torch.rand(4)
        self.assertFalse(torch.equal(th_1, th_2))

    def test_cpu_fallback_when_no_gpu_available(self) -> None:
        orig_cudnn_det = torch.backends.cudnn.deterministic
        orig_cudnn_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.backends.mps.is_available", return_value=False),
                patch("torch.backends.mps.is_built", return_value=False),
                patch("torch.manual_seed") as mock_torch_seed,
                patch("torch.cuda.manual_seed_all") as mock_cuda_seed,
            ):
                device = resolve_device("auto")
                self.assertEqual(device, torch.device("cpu"))

                info = get_device_info()
                self.assertFalse(info["cuda_available"])
                self.assertFalse(info["mps_available"])
                self.assertEqual(info["default_device"], "cpu")

                state = set_seed(seed=42, deterministic=True, device="auto")
                self.assertEqual(state.selected_device, "cpu")
                self.assertFalse(state.cuda_available)
                self.assertFalse(state.mps_available)
                mock_torch_seed.assert_called_once_with(42)
                mock_cuda_seed.assert_not_called()
                self.assertFalse(torch.backends.cudnn.deterministic)
                self.assertTrue(torch.backends.cudnn.benchmark)
        finally:
            torch.backends.cudnn.deterministic = orig_cudnn_det
            torch.backends.cudnn.benchmark = orig_cudnn_bench

    def test_explicit_unavailable_device_raises(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_device("mps")
        with self.assertRaises(ValueError):
            resolve_device("tpu")

    def test_invalid_seeds_rejected(self) -> None:
        for bad_seed in (-1, 2**32, True, False, 1.5):
            with self.assertRaises(ValueError):
                set_seed(seed=bad_seed)
            with self.assertRaises(ValueError):
                make_torch_generator(seed=bad_seed)


if __name__ == "__main__":
    unittest.main()
