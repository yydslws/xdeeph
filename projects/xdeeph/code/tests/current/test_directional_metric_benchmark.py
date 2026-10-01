
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

#!/usr/bin/env python3
import unittest

import numpy as np

from analysis.directional_metric_benchmark import (
    aggregate_metric_rows,
    benchmark_report,
    direction_protocol,
    derivative_consistency,
    fourier_metrics,
    geometry_metrics,
    local_interpolation_error,
    local_smoothness_profile,
    normalization_values,
    pareto_front,
    polynomial_residual,
    response_curve,
)


class DirectionalMetricTests(unittest.TestCase):
    def test_cubic_polynomial_has_zero_residual(self) -> None:
        steps = np.asarray([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
        values = (steps**3 + 2.0 * steps)[:, None]
        score, residual, _ = polynomial_residual(np.zeros(1), values, steps)
        self.assertLess(score, 1e-12)
        self.assertLess(residual, 1e-12)

    def test_derivative_consistency_is_zero_for_linear_response(self) -> None:
        plus_h = np.asarray([2.0])
        minus_h = np.asarray([-2.0])
        plus_half = np.asarray([1.0])
        minus_half = np.asarray([-1.0])
        self.assertLess(derivative_consistency(plus_h, minus_h, plus_half, minus_half, 10.0), 1e-12)

    def test_interpolation_detects_center_spike(self) -> None:
        offsets = np.asarray([1.0, 2.0, 3.0])
        side = np.asarray([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
        score, error = local_interpolation_error(np.asarray([4.0]), side, offsets)
        self.assertGreater(score, 0.3)
        self.assertAlmostEqual(error, 4.0, places=10)

    def test_fourier_metrics_separate_first_harmonic_from_high_frequency(self) -> None:
        theta = np.deg2rad(np.arange(72) * 5.0)
        low = np.cos(theta)[:, None]
        high = (np.cos(theta) + 0.4 * np.cos(12 * theta))[:, None]
        low_metrics = fourier_metrics(low)
        high_metrics = fourier_metrics(high)
        self.assertLess(low_metrics["high_frequency_energy_fraction"], 1e-10)
        self.assertGreater(high_metrics["high_frequency_energy_fraction"], 0.05)
        self.assertGreater(high_metrics["spectral_entropy"], low_metrics["spectral_entropy"])

    def test_smooth_circle_has_low_curvature_residual(self) -> None:
        theta = np.deg2rad(np.arange(72) * 5.0)
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        metrics = geometry_metrics(circle)
        self.assertLess(metrics["curvature_residual"], 0.05)

    def test_normalization_variants_are_explicit(self) -> None:
        values = normalization_values(2.0, 4.0, 8.0)
        self.assertAlmostEqual(values["response"], 0.5, places=10)
        self.assertEqual(values["global"], 0.25)
        self.assertEqual(values["absolute"], 2.0)

    def test_direction_protocol_preserves_magnitude_and_closes(self) -> None:
        protocol = direction_protocol(np.asarray([0.0, 0.0, 2.0]), "s0")
        full = protocol["records"][:73]
        vectors = np.asarray([row["vector"] for row in full])
        self.assertEqual(len(full), 73)
        self.assertEqual(len(protocol["records"][73:]), 36)
        self.assertTrue(np.allclose(vectors[0], vectors[-1]))
        self.assertTrue(np.allclose(np.linalg.norm(vectors, axis=1), 2.0))

    def test_local_profile_has_three_methods(self) -> None:
        center = np.asarray([0.0])
        samples = {float(step): np.asarray([step ** 3 + 2 * step]) for step in (-20, -10, -5, -2.5, 2.5, 5, 10, 20)}
        profile = local_smoothness_profile(samples, center)
        self.assertEqual(profile["status"], "complete")
        self.assertLess(profile["taylor_residual"]["5.0"], 1e-10)
        linear = {float(step): np.asarray([step]) for step in (-20, -10, -5, -2.5, 2.5, 5, 10, 20)}
        self.assertLess(local_smoothness_profile(linear, center)["derivative_consistency"]["5.0"], 1e-10)

    def test_response_curve_and_pareto_are_nonranking_response_safe(self) -> None:
        curve = response_curve(np.zeros((1,)), np.asarray([[0.0], [3.0]]), [0, 5])
        self.assertEqual(curve["summary"]["max"], 3.0)
        rows = [{"model_id": "a", "val_mae": 1.0, "taylor_residual": 2.0, "derivative_consistency": 2.0, "interpolation_error": 2.0},
                {"model_id": "b", "val_mae": 2.0, "taylor_residual": 1.0, "derivative_consistency": 1.0, "interpolation_error": 1.0}]
        self.assertEqual({row["model_id"] for row in pareto_front(rows)}, {"a", "b"})
        self.assertEqual(len(aggregate_metric_rows([{"model_id": "a", "structure_id": "s", "value": 1.0}, {"model_id": "a", "structure_id": "s", "value": 3.0}])), 1)
        self.assertEqual(benchmark_report(rows)["model_count"], 2)


if __name__ == "__main__":
    unittest.main()
