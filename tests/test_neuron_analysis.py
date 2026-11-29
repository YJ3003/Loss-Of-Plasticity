"""Unit tests for Milestone 5: architecture-independent neuron activity analysis."""

import unittest
import warnings

import numpy as np

from src.network import TransparentMLP
from src.neuron_analysis import (
    NeuronActivationStats,
    NeuronAnalysisResult,
    analyze_activations,
    analyze_mlp_activations,
    compute_cosine_similarity_matrix,
    compute_neuron_statistics,
    compute_pearson_correlation_matrix,
)


class TestNeuronAnalysis(unittest.TestCase):
    """Verify statistics, cosine/Pearson matrices, edge cases, and wide layers."""

    def test_example_1_identical_activation_vectors(self) -> None:
        A = np.array(
            [
                [0.1, 0.1, 0.9],
                [0.4, 0.4, 0.2],
                [0.8, 0.8, 0.5],
                [0.6, 0.6, 0.1],
            ]
        )
        result = analyze_activations(A)

        self.assertAlmostEqual(result.cosine_similarity[0, 1], 1.0, places=12)
        self.assertAlmostEqual(result.pearson_correlation[0, 1], 1.0, places=12)

    def test_example_2_opposite_activation_patterns(self) -> None:
        A = np.array(
            [
                [0.1, 0.9],
                [0.3, 0.7],
                [0.7, 0.3],
                [0.9, 0.1],
            ]
        )
        corr = compute_pearson_correlation_matrix(A)
        self.assertAlmostEqual(corr[0, 1], -1.0, places=12)
        self.assertAlmostEqual(corr[1, 0], -1.0, places=12)

    def test_example_3_different_magnitudes_diverge_cosine_and_pearson(self) -> None:
        # Neuron 0 and Neuron 1 move in opposite directions around their means
        # (Pearson = -1.0), yet both are positive so cosine similarity is > 0.
        # Neuron 0 and Neuron 2 differ only by a constant offset +1.0:
        # Pearson correlation is invariant to shifts (= 1.0), while cosine < 1.0.
        A = np.array(
            [
                [0.2, 0.8, 1.2],
                [0.4, 0.6, 1.4],
                [0.6, 0.4, 1.6],
                [0.8, 0.2, 1.8],
            ]
        )
        result = analyze_activations(A)

        cos_01 = result.cosine_similarity[0, 1]
        corr_01 = result.pearson_correlation[0, 1]
        self.assertGreater(cos_01, 0.5)
        self.assertAlmostEqual(corr_01, -1.0, places=12)

        cos_02 = result.cosine_similarity[0, 2]
        corr_02 = result.pearson_correlation[0, 2]
        self.assertLess(cos_02, 0.98)
        self.assertAlmostEqual(corr_02, 1.0, places=12)

    def test_example_4_zero_norm_vector_handled_safely(self) -> None:
        A = np.array(
            [
                [0.2, 0.0, 0.9],
                [0.4, 0.0, 0.3],
                [0.6, 0.0, 0.7],
                [0.8, 0.0, 0.1],
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyze_activations(A)

        self.assertEqual(len(caught), 0)
        self.assertEqual(result.stats.mean[1], 0.0)
        self.assertEqual(result.stats.std[1], 0.0)
        self.assertEqual(result.stats.min[1], 0.0)
        self.assertEqual(result.stats.max[1], 0.0)
        self.assertEqual(result.stats.active_fraction[1], 0.0)

        # Zero neuron produces NaN in its cosine and Pearson row/column & diagonal.
        self.assertTrue(np.all(np.isnan(result.cosine_similarity[1, :])))
        self.assertTrue(np.all(np.isnan(result.cosine_similarity[:, 1])))
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[1, :])))
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[:, 1])))

        # Non-zero non-constant neurons still have valid diagonal 1.0.
        self.assertAlmostEqual(result.cosine_similarity[0, 0], 1.0, places=12)
        self.assertAlmostEqual(result.pearson_correlation[2, 2], 1.0, places=12)

    def test_example_5_constant_vectors_produce_nan_pearson(self) -> None:
        # Include 0.1 repeated, where floating-point mean can produce 1e-17 residuals.
        A = np.array(
            [
                [0.2, 0.1, 0.7],
                [0.4, 0.1, 0.7],
                [0.6, 0.1, 0.7],
                [0.8, 0.1, 0.7],
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyze_activations(A)

        self.assertEqual(len(caught), 0)
        self.assertEqual(result.stats.std[1], 0.0)
        self.assertEqual(result.stats.std[2], 0.0)

        # Pearson correlation is undefined (NaN) for any pair involving a constant neuron.
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[1, :])))
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[:, 1])))
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[2, :])))
        self.assertTrue(np.all(np.isnan(result.pearson_correlation[:, 2])))
        self.assertAlmostEqual(result.pearson_correlation[0, 0], 1.0, places=12)

        # Positive constant vectors still have well-defined cosine similarity (= 1.0).
        self.assertAlmostEqual(result.cosine_similarity[1, 1], 1.0, places=12)
        self.assertAlmostEqual(result.cosine_similarity[1, 2], 1.0, places=12)

    def test_example_6_large_activation_matrix_256_plus_neurons(self) -> None:
        rng = np.random.default_rng(123)
        num_samples = 32
        num_neurons = 256
        A = rng.uniform(0.0, 1.0, size=(num_samples, num_neurons))

        # Force two columns to be identical and two to be opposite for exact checks.
        A[:, 10] = A[:, 5]
        A[:, 200] = 1.0 - A[:, 5]

        result = analyze_activations(A, threshold=0.5)
        self.assertEqual(result.num_samples, num_samples)
        self.assertEqual(result.num_hidden_neurons, num_neurons)
        self.assertEqual(result.activations.shape, (num_samples, num_neurons))
        self.assertEqual(result.stats.mean.shape, (num_neurons,))
        self.assertEqual(result.cosine_similarity.shape, (num_neurons, num_neurons))
        self.assertEqual(result.pearson_correlation.shape, (num_neurons, num_neurons))

        np.testing.assert_allclose(np.diag(result.cosine_similarity), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.diag(result.pearson_correlation), 1.0, atol=1e-12)
        np.testing.assert_array_equal(result.cosine_similarity, result.cosine_similarity.T)
        np.testing.assert_array_equal(
            result.pearson_correlation, result.pearson_correlation.T
        )

        self.assertAlmostEqual(result.cosine_similarity[5, 10], 1.0, places=12)
        self.assertAlmostEqual(result.pearson_correlation[5, 10], 1.0, places=12)
        self.assertAlmostEqual(result.pearson_correlation[5, 200], -1.0, places=12)

    def test_per_neuron_statistics_and_threshold_frequency(self) -> None:
        # Strict ">" threshold test: 0.5 does NOT exceed 0.5.
        A = np.array(
            [
                [0.0, 0.5],
                [0.5, 0.6],
                [1.0, 0.7],
                [0.5, 0.8],
            ]
        )
        stats = compute_neuron_statistics(A, threshold=0.5)
        self.assertIsInstance(stats, NeuronActivationStats)
        self.assertEqual(stats.threshold, 0.5)

        np.testing.assert_allclose(stats.mean, [0.5, 0.65], atol=1e-12)
        np.testing.assert_allclose(
            stats.std,
            [np.std(A[:, 0], ddof=0), np.std(A[:, 1], ddof=0)],
            atol=1e-12,
        )
        np.testing.assert_allclose(stats.min, [0.0, 0.5], atol=1e-12)
        np.testing.assert_allclose(stats.max, [1.0, 0.8], atol=1e-12)
        np.testing.assert_allclose(stats.active_fraction, [0.25, 0.75], atol=1e-12)

        custom_stats = compute_neuron_statistics(A, threshold=0.75)
        np.testing.assert_allclose(custom_stats.active_fraction, [0.25, 0.25], atol=1e-12)

    def test_symmetry_diagonal_and_array_independence(self) -> None:
        A = np.array(
            [
                [0.1, 0.9, 0.0],
                [0.5, 0.4, 0.0],
                [0.9, 0.2, 0.0],
            ]
        )
        A_orig = A.copy()
        result = analyze_activations(A)

        # Mutating caller input does not alter stored activations.
        A[0, 0] = 999.0
        np.testing.assert_array_equal(result.activations, A_orig)

        # Mutating to_dict() arrays does not alter result arrays.
        exported = result.to_dict()
        exported["cosine_similarity"][0, 1] = -999.0
        self.assertNotEqual(result.cosine_similarity[0, 1], -999.0)

        # Symmetry holds even with NaNs present.
        np.testing.assert_array_equal(result.cosine_similarity, result.cosine_similarity.T)
        np.testing.assert_array_equal(
            result.pearson_correlation, result.pearson_correlation.T
        )

    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            analyze_activations(np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            analyze_activations(np.zeros((2, 2, 2)))
        with self.assertRaises(ValueError):
            analyze_activations(np.empty((0, 3)))
        with self.assertRaises(ValueError):
            analyze_activations(np.empty((3, 0)))
        with self.assertRaises(ValueError):
            analyze_activations(np.array([[0.1, np.nan], [0.2, 0.3]]))
        with self.assertRaises(ValueError):
            analyze_activations(np.array([[0.1, np.inf], [0.2, 0.3]]))
        with self.assertRaises(ValueError):
            analyze_activations(np.array([[0.1, 0.2], [0.3, 0.4]]), threshold=np.nan)
        with self.assertRaises(ValueError):
            analyze_activations(np.array([[0.1, 0.2], [0.3, 0.4]]), threshold=True)

    def test_mlp_integration_preserves_weights_and_supports_arbitrary_widths(self) -> None:
        network = TransparentMLP(input_size=4, hidden_size=16, output_size=2, seed=7)
        before = network.get_parameters()

        X = np.array(
            [
                [0.2, -0.5, 1.0, 0.3],
                [-1.0, 0.4, 0.1, -0.8],
                [0.7, 0.9, -0.3, 0.5],
                [0.0, 0.0, 0.2, -0.1],
            ]
        )
        result = analyze_mlp_activations(network, X, threshold=0.5)
        self.assertIsInstance(result, NeuronAnalysisResult)
        self.assertEqual(result.num_samples, 4)
        self.assertEqual(result.num_hidden_neurons, 16)
        self.assertEqual(result.cosine_similarity.shape, (16, 16))
        self.assertEqual(result.pearson_correlation.shape, (16, 16))

        expected = analyze_activations(network.forward(X).A1, threshold=0.5)
        np.testing.assert_allclose(result.activations, expected.activations, atol=1e-12)
        np.testing.assert_allclose(
            result.cosine_similarity, expected.cosine_similarity, atol=1e-12
        )
        np.testing.assert_allclose(
            result.pearson_correlation, expected.pearson_correlation, atol=1e-12
        )

        # Verify weights/biases remain untouched.
        after = network.get_parameters()
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(before[name], after[name])


if __name__ == "__main__":
    unittest.main()
