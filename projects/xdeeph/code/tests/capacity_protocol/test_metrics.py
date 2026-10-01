#!/share/lws/environments/deeph/bin/python
"""Synthetic checks for finite-difference and Taylor-residual metrics."""

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import unittest

import numpy as np

from evaluation.smoothness.metrics import centered_derivative, local_smoothness, one_sided_derivatives, relative_difference, signal_to_noise, taylor_residual


def scalar(function, x: float) -> np.ndarray:
    return np.asarray([[function(x)]], dtype=np.float64)


class SmoothnessErrorTests(unittest.TestCase):
    def test_constant_hamiltonian_has_zero_errors(self) -> None:
        center = scalar(lambda _: 2.0, 0.0)
        right, left = one_sided_derivatives(center, center, center, 0.1)
        derivative = centered_derivative(center, center, 0.1)
        self.assertEqual(relative_difference(right, left), 0.0)
        self.assertEqual(relative_difference(derivative, derivative), 0.0)

    def test_linear_hamiltonian_is_scale_consistent(self) -> None:
        function = lambda x: 3.5 * x - 1.0
        center = scalar(function, 0.0)
        right, left = one_sided_derivatives(center, scalar(function, 0.1), scalar(function, -0.1), 0.1)
        small = centered_derivative(scalar(function, 0.1), scalar(function, -0.1), 0.1)
        large = centered_derivative(scalar(function, 0.5), scalar(function, -0.5), 0.5)
        self.assertLess(relative_difference(right, left), 1e-14)
        self.assertLess(relative_difference(small, large), 1e-14)

    def test_cubic_derivative_converges_as_step_shrinks(self) -> None:
        function = lambda x: x**3 + 2.0 * x
        derivative_01 = centered_derivative(scalar(function, 0.1), scalar(function, -0.1), 0.1)
        derivative_025 = centered_derivative(scalar(function, 0.25), scalar(function, -0.25), 0.25)
        derivative_05 = centered_derivative(scalar(function, 0.5), scalar(function, -0.5), 0.5)
        self.assertLess(abs(derivative_01.item() - 2.0), abs(derivative_025.item() - 2.0))
        self.assertLess(abs(derivative_025.item() - 2.0), abs(derivative_05.item() - 2.0))

    def test_quadratic_one_sided_mismatch_shrinks_with_step(self) -> None:
        function = lambda x: x**2 + x
        center = scalar(function, 0.0)
        right_small, left_small = one_sided_derivatives(center, scalar(function, 0.1), scalar(function, -0.1), 0.1)
        right_large, left_large = one_sided_derivatives(center, scalar(function, 0.5), scalar(function, -0.5), 0.5)
        self.assertLess(relative_difference(right_small, left_small), relative_difference(right_large, left_large))

    def test_cusp_is_detected_by_one_sided_derivatives(self) -> None:
        function = lambda x: x + abs(x)
        center = scalar(function, 0.0)
        right, left = one_sided_derivatives(center, scalar(function, 0.1), scalar(function, -0.1), 0.1)
        self.assertGreater(relative_difference(right, left), 1.9)

    def test_local_score_is_the_largest_failure_mode(self) -> None:
        self.assertEqual(local_smoothness(0.2, [0.1, 0.3]), 0.3)

    def test_cubic_taylor_fit_has_negligible_residual(self) -> None:
        steps = np.asarray([-0.5, -0.25, -0.1, 0.1, 0.25, 0.5])
        function = lambda x: 1.2 + 3.0 * x - 2.0 * x**2 + 0.75 * x**3
        center = scalar(function, 0.0)
        samples = np.stack([scalar(function, step) for step in steps])
        score, residual, response = taylor_residual(center, samples, steps)
        self.assertLess(score, 1e-13)
        self.assertLess(residual, 1e-13)
        self.assertGreater(response, 0.0)

    def test_taylor_score_is_invariant_to_response_scale(self) -> None:
        steps = np.asarray([-0.5, -0.25, -0.1, 0.1, 0.25, 0.5])
        function = lambda x: 0.3 * x + x**4
        center = scalar(function, 0.0)
        samples = np.stack([scalar(function, step) for step in steps])
        scaled_center, scaled_samples = 100.0 * center, 100.0 * samples
        score, _, _ = taylor_residual(center, samples, steps)
        scaled_score, _, _ = taylor_residual(scaled_center, scaled_samples, steps)
        self.assertGreater(score, 1e-3)
        self.assertAlmostEqual(score, scaled_score, places=12)

    def test_constant_taylor_response_has_zero_score(self) -> None:
        steps = np.asarray([-0.5, -0.25, -0.1, 0.1, 0.25, 0.5])
        center = scalar(lambda _: 2.0, 0.0)
        samples = np.stack([center] * len(steps))
        score, residual, response = taylor_residual(center, samples, steps)
        self.assertEqual(score, 0.0)
        self.assertEqual(residual, 0.0)
        self.assertEqual(response, 0.0)

    def test_snr_is_a_diagnostic_ratio(self) -> None:
        self.assertAlmostEqual(signal_to_noise(response_norm=20.0, zero_noise_norm=2.0, sample_count=4), 5.0)


if __name__ == "__main__":
    unittest.main()
