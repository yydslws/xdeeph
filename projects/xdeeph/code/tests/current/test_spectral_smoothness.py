"""Synthetic, CPU-only acceptance tests for spec-rough-v1."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from analysis.directional_metric_benchmark import fourier_metrics
from evaluation.spectral import (
    PRIMARY_PARTITION, PROTOCOL_ID, aggregate_curves, curve_metrics,
    paired_compare, partition_masks, power_spectrum, replicate_spectra,
)


ANGLES = np.arange(72) * 5.0
THETA = np.deg2rad(ANGLES)


def noise(rng, width=4096):
    return (rng.normal(size=(72, width)) + 1j * rng.normal(size=(72, width))) / np.sqrt(2)


def grid(model="a", Es=(2, 3, 4, 5), rhos=(.1, .2, .3, .4)):
    # Minimal complete, labelled curve_metrics-style records.
    return [{"model_id": model, "partition": PRIMARY_PARTITION,
             "structure_id": f"s{i}", "path_id": f"p{j}", "protocol_id": PROTOCOL_ID,
             "K": 4, "plateau_band": (20, 35), "status": "available", "reason": None,
             "E": float(Es[i]), "rho_candidate": float(rhos[i])}
            for i in range(4) for j in range(2)]


class SpectrumTests(unittest.TestCase):
    def test_complex_cos_sin_and_signed_exponentials(self):
        for harmonic, signal, expected in (
            (1, (1 + 2j) * np.cos(THETA), 2.5),
            (2, (2 - 1j) * np.sin(2 * THETA), 2.5),
            (3, np.exp(3j * THETA), 1.0),
            (3, np.exp(-3j * THETA), 1.0),
        ):
            with self.subTest(harmonic=harmonic, expected=expected):
                result = power_spectrum(signal[:, None], ANGLES)
                reference = np.zeros(37)
                reference[harmonic] = expected
                np.testing.assert_allclose(result["power"], reference, atol=1e-28, rtol=1e-13)
        negative = power_spectrum(np.exp(-3j * THETA)[:, None], ANGLES)
        self.assertEqual(negative["signed_orders"][np.argmax(negative["signed_power"])], -3)

    def test_nyquist_is_counted_once_and_parseval_includes_dc(self):
        result = power_spectrum(((-1.0) ** np.arange(72))[:, None], ANGLES)
        self.assertAlmostEqual(result["power"][36], 1.0)
        self.assertAlmostEqual(result["power"].sum(), 1.0)
        self.assertEqual(np.count_nonzero(np.abs(result["signed_orders"]) == 36), 1)
        rng = np.random.default_rng(8)
        values = noise(rng, width=12).reshape(72, 3, 4) + (2 + 3j)
        result = power_spectrum(values, ANGLES)
        self.assertAlmostEqual(result["power"].sum(), np.mean(np.sum(abs(values) ** 2, axis=(1, 2))), places=10)
        self.assertAlmostEqual(result["power"][1:].sum(), np.mean(np.sum(abs(values - values.mean(axis=0)) ** 2, axis=(1, 2))), places=10)

    def test_historical_complex_regression(self):
        values = ((1 + 1j) * np.cos(THETA))[:, None]
        old = fourier_metrics(values)["high_frequency_energy_fraction"]
        P = power_spectrum(values, ANGLES)["power"]
        new = curve_metrics(P, np.zeros(37), K=4, plateau_band=(20, 35))["high_frequency_energy_fraction"]
        self.assertAlmostEqual(old, 0.5, places=12)
        self.assertLess(new, 1e-12)

    def test_closure_never_enters_fft(self):
        values = np.exp(1j * THETA)[:, None]
        original = power_spectrum(values, ANGLES)
        extended = power_spectrum(np.concatenate([values, [[1234 + 500j]]]), np.arange(73) * 5)
        np.testing.assert_array_equal(original["power"], extended["power"])
        self.assertAlmostEqual(extended["closure_error"], abs(1233 + 500j))
        pair = replicate_spectra(np.concatenate([values, values[:1]]),
                                 np.concatenate([values, [[9 + 0j]]]), np.arange(73) * 5)
        np.testing.assert_array_equal(pair["N"], np.zeros(37))
        self.assertEqual(pair["closure_error_a"], 0)
        self.assertEqual(pair["closure_error_b"], 8)
        self.assertEqual(pair["zero_repeat_difference"], 0)

    def test_replicate_definitions_and_swap_symmetry(self):
        rng = np.random.default_rng(7)
        a, b = noise(rng, 8), noise(rng, 8)
        pair = replicate_spectra(a, b, ANGLES)
        np.testing.assert_allclose(pair["P"], (power_spectrum(a, ANGLES)["power"] + power_spectrum(b, ANGLES)["power"]) / 2)
        np.testing.assert_allclose(pair["N"], power_spectrum(a - b, ANGLES)["power"] / 2)
        swapped = replicate_spectra(b, a, ANGLES)
        np.testing.assert_array_equal(pair["P"], swapped["P"])
        np.testing.assert_array_equal(pair["N"], swapped["N"])
        self.assertAlmostEqual(pair["zero_repeat_difference"], np.linalg.norm(a[0] - b[0]))

    def test_white_noise_flatness_nyquist_and_E(self):
        rng = np.random.default_rng(20261008)
        pair = replicate_spectra(noise(rng), noise(rng), ANGLES)
        for key in ("P", "N"):
            ordinary = pair[key][1:36]
            np.testing.assert_allclose(ordinary / ordinary.mean(), np.ones(35), atol=.08)
            self.assertAlmostEqual(pair[key][36] / ordinary.mean(), .5, delta=.05)
        result = curve_metrics(pair["P"], pair["N"], K=4, plateau_band=(20, 35))
        self.assertAlmostEqual(result["E"], 1, delta=.04)
        self.assertFalse(result["plateau_flag"])

    def test_smooth_signal_noise_and_excess_high_harmonic(self):
        rng = np.random.default_rng(31)
        a, b = noise(rng, 2048), noise(rng, 2048)
        smooth = 3 * np.exp(1j * THETA)[:, None]
        pair = replicate_spectra(smooth + a, smooth + b, ANGLES)
        smooth_result = curve_metrics(pair["P"], pair["N"], K=4, plateau_band=(20, 35))
        self.assertAlmostEqual(smooth_result["E"], 1, delta=.04)
        rough = smooth + .5 * np.exp(12j * THETA)[:, None]
        results = []
        for scale in (.1, 1, 10):
            pair = replicate_spectra(rough + scale * a, rough + scale * b, ANGLES)
            results.append(curve_metrics(pair["P"], pair["N"], K=4, plateau_band=(20, 35)))
        self.assertGreater(results[0]["E"], results[1]["E"])
        self.assertGreater(results[1]["E"], results[2]["E"])
        self.assertGreater(results[0]["rho_candidate"], results[1]["rho_candidate"])
        self.assertGreater(results[1]["rho_candidate"], results[2]["rho_candidate"])
        self.assertAlmostEqual(results[-1]["E"], 1, delta=.05)

    def test_invalid_inputs_and_empty_partition(self):
        good = np.ones((72, 2), dtype=complex)
        for values, angles in (
            (good[:71], ANGLES[:71]), (good, ANGLES[::-1]), (good, ANGLES + 1),
            (good, ANGLES[:, None]), (good, ANGLES[:-1]), (np.ones(72), ANGLES),
            (np.full((72, 2), np.nan), ANGLES), (good, ANGLES.astype(complex)),
            (np.ones((73, 2)), np.arange(73) * 4.9),
        ):
            with self.subTest(shape=np.shape(values), angles=np.shape(angles)):
                with self.assertRaises(ValueError):
                    power_spectrum(values, angles)
        with self.assertRaises(ValueError):
            replicate_spectra(good, np.ones((72, 3)), ANGLES)
        result = power_spectrum(np.zeros((72, 0)), ANGLES)
        self.assertEqual(result["reason"], "empty_partition")
        np.testing.assert_array_equal(result["power"], np.zeros(37))


class CurveTests(unittest.TestCase):
    def test_exact_ratios_dc_exclusion_and_low_order_fraction(self):
        P, N = np.zeros(37), np.zeros(37)
        P[0], P[1], P[5], P[36] = 10000, 6, 3, 1
        N[5], N[36] = .5, .5
        result = curve_metrics(P, N, K=4, plateau_band=(5, 5))
        self.assertEqual(result["E"], 4)
        self.assertEqual(result["rho_candidate"], .3)
        self.assertEqual(result["low_order_energy_fraction"], .6)
        self.assertEqual(result["high_frequency_energy_fraction"], .4)
        self.assertEqual(result["plateau_ratio"], 6)
        self.assertTrue(result["plateau_flag"])
        self.assertEqual(curve_metrics(P, N, K=35, plateau_band=(5, 5))["E"], 2)

    def test_zero_noise_zero_response_and_clipped_candidate(self):
        P, N = np.zeros(37), np.zeros(37)
        self.assertEqual(curve_metrics(P, N, K=4, plateau_band=(20, 35))["reason"], "no_directional_response")
        P[12] = 2
        result = curve_metrics(P, N, K=4, plateau_band=(20, 35))
        self.assertEqual(result["reason"], "noise_not_estimated")
        self.assertIsNone(result["E"])
        self.assertEqual(result["rho_candidate"], 1)
        self.assertIsNone(result["plateau_flag"])
        N[12] = 3
        self.assertEqual(curve_metrics(P, N, K=4, plateau_band=(20, 35))["rho_candidate"], 0)

    def test_gamma_and_unavailable_fit_reasons(self):
        P = np.zeros(37)
        P[1:] = np.exp(-.4 * np.arange(1, 37))
        N = np.zeros(37)
        N[8:] = 1
        result = curve_metrics(P, N, K=4, plateau_band=(20, 35))
        self.assertEqual(result["k_knee"], 8)
        self.assertAlmostEqual(result["gamma"], .4, places=12)
        self.assertEqual(curve_metrics(P, np.zeros(37), K=4, plateau_band=(20, 35))["gamma_reason"], "no_knee")
        N[2] = 1
        self.assertEqual(curve_metrics(P, N, K=4, plateau_band=(20, 35))["gamma_reason"], "insufficient_fit_points")
        N[2] = 0
        P[4] = 0
        self.assertEqual(curve_metrics(P, N, K=4, plateau_band=(20, 35))["gamma_reason"], "nonpositive_fit_power")

    def test_plateau_bounds_and_flag_boundaries(self):
        N = np.ones(37)
        for ratio, flagged in ((1 / 3, False), (3, False), (.2, True), (4, True)):
            self.assertEqual(curve_metrics(N * ratio, N, K=4, plateau_band=(20, 35))["plateau_flag"], flagged)

    def test_invalid_spectra_and_configuration(self):
        P = np.ones(37)
        for invalid in (np.ones(36), np.full(37, np.inf), -P, P.astype(complex)):
            with self.assertRaises(ValueError):
                curve_metrics(invalid, P, K=4, plateau_band=(20, 35))
        for K in (-1, 36, 4.0, True):
            with self.assertRaises(ValueError):
                curve_metrics(P, P, K=K, plateau_band=(20, 35))
        for band in ((0, 35), (20, 36), (30, 20), (20., 35), (True, 35), (20,)):
            with self.assertRaises(ValueError):
                curve_metrics(P, P, K=4, plateau_band=band)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1],
                              [0, 0, 0, 0, 1], [0, 0, 0, 1, 0],
                              [-1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                              [0, 0, 0, 1, 2], [0, 0, 0, 2, 1]])
        self.index = self.keys[:, 3:].T
        self.attr = np.array([0, 0, 2, 2, 3, 3, 2, 2])[:, None]
        self.valid = np.ones((8, 2), dtype=bool)
        self.valid[2, 1] = False

    def masks(self, **overrides):
        args = dict(edge_index=self.index, edge_attr=self.attr, edge_key=self.keys,
                    target_index=0, shape_mask=self.valid)
        args.update(overrides)
        return partition_masks(**args)

    def test_canonical_partitions_padding_and_periodic_self_hopping(self):
        masks = self.masks()
        np.testing.assert_array_equal(masks["full"].any(axis=1), [1, 1, 1, 0, 1, 0, 1, 0])
        np.testing.assert_array_equal(masks["onsite"].any(axis=1), [1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(masks["hopping"].any(axis=1), [0, 0, 1, 0, 1, 0, 1, 0])
        np.testing.assert_array_equal(masks["near-target"].any(axis=1), [1, 0, 1, 0, 1, 0, 0, 0])
        for mask in masks.values():
            self.assertFalse(mask[2, 1])
        # Target 1 is the second endpoint of the canonical edge (0, 1).
        self.assertTrue(self.masks(target_index=1)["near-target"][2, 0])
        self.assertFalse(self.masks(target_index=9)["near-target"].any())
        np.testing.assert_array_equal(masks["onsite"] | masks["hopping"], masks["full"])

    def test_invalid_graph_geometry(self):
        for overrides in (
            {"edge_key": self.keys[:-1]}, {"edge_key": self.keys.astype(float)},
            {"edge_key": np.zeros_like(self.keys)}, {"edge_index": self.index.T},
            {"edge_attr": np.full((8, 1), np.nan)}, {"shape_mask": np.full((8, 2), 2)},
            {"target_index": -1}, {"target_index": True}, {"tolerance": -1},
        ):
            with self.subTest(overrides=list(overrides)):
                with self.assertRaises(ValueError):
                    self.masks(**overrides)
        keys = self.keys.copy()
        keys[3, 0] = 5
        with self.assertRaisesRegex(ValueError, "missing reverse edge"):
            self.masks(edge_key=keys)


class AggregationTests(unittest.TestCase):
    def test_cluster_bootstrap_matches_manual_structure_resampling(self):
        rows = grid()
        # Different path values ensure independent path sampling would be wrong.
        for row in rows:
            if row["path_id"] == "p1":
                row["E"] += 10
        result = aggregate_curves(rows, samples=1000, seed=12)[0]
        values = np.asarray([r["E"] for r in rows]).reshape(4, 2)
        draws = np.random.default_rng(12).integers(0, 4, size=(1000, 4))
        reference = np.median(values[draws].reshape(1000, 8), axis=1)
        np.testing.assert_array_equal(result["E_ci"], np.percentile(reference, [2.5, 97.5]))
        self.assertEqual(result["E"], np.median(values))
        self.assertEqual(result, aggregate_curves(rows[::-1], samples=1000, seed=12)[0])

    def test_detection_gate_strictly_greater_than_one(self):
        for E, detected in ((1, False), (.8, False), (2, True)):
            result = aggregate_curves(grid(Es=(E,) * 4))[0]
            self.assertEqual(result["detected"], detected)
            self.assertEqual(result["rho_status"], "detected" if detected else "below_detection_limit")
            self.assertAlmostEqual(result["rho_candidate"], .25)
            if detected:
                self.assertEqual(result["rho"], result["rho_candidate"])
            else:
                self.assertIsNone(result["rho"])
                self.assertIsNone(result["rho_ci"])
        # Positive median alone is insufficient: cluster CI still crosses 1.
        result = aggregate_curves(grid(Es=(.5, 2, 3, 4)))[0]
        self.assertGreater(result["E"], 1)
        self.assertFalse(result["detected"])

    def test_grouping_and_no_partial_aggregation(self):
        self.assertEqual(len(aggregate_curves(grid("a") + grid("b"))), 2)
        rows = grid()
        rows[0].update(status="unavailable", reason="noise_not_estimated", E=None)
        result = aggregate_curves(rows)[0]
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "noise_not_estimated")
        self.assertEqual(result["curve_count"], 8)
        self.assertIsNone(result["E"])
        self.assertIsNone(result["rho"])
        self.assertEqual(paired_compare(rows, grid("b"))["status"], "unavailable")

    def test_incomplete_duplicate_misaligned_or_mixed_config_rejected(self):
        for rows in ([], grid()[:-1], grid() + [grid()[0]]):
            with self.assertRaises(ValueError):
                aggregate_curves(rows)
        for key, value in (("path_id", "wrong"), ("protocol_id", "old"),
                           ("K", 5), ("plateau_band", (21, 35)), ("E", np.nan),
                           ("rho_candidate", 2), ("E", "2"), ("E", 2 + 0j), ("structure_id", "")):
            rows = grid()
            rows[0][key] = value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    aggregate_curves(rows)
        for samples, seed in ((0, 42), (True, 42), (100, -1), (100, 1.5)):
            with self.assertRaises(ValueError):
                aggregate_curves(grid(), samples=samples, seed=seed)

    def test_identical_pairs_exact_zero_and_alignment(self):
        result = paired_compare(grid(), grid("b")[::-1])
        for metric in ("E", "rho_candidate", "rho"):
            self.assertEqual(result[metric + "_difference"], 0)
            self.assertEqual(result[metric + "_difference_ci"], (0, 0))
        self.assertFalse(result["E_significant"])
        self.assertFalse(result["rho_significant"])
        self.assertEqual(result, paired_compare(grid(), grid("b")[::-1]))
        for key in ("structure_id", "path_id", "partition"):
            other = grid("b")
            for row in other:
                row[key] += "_different"
            with self.assertRaises(ValueError):
                paired_compare(grid(), other)

    def test_paired_differences_use_same_draws_and_detection_gate(self):
        a, b = grid(), grid("b", Es=(3, 4, 5, 6), rhos=(.2, .3, .4, .5))
        result = paired_compare(a, b)
        np.testing.assert_allclose(result["E_difference_ci"], [-1, -1])
        np.testing.assert_allclose(result["rho_difference_ci"], [-.1, -.1])
        self.assertTrue(result["E_significant"])
        self.assertTrue(result["rho_significant"])
        result = paired_compare(a, grid("b", Es=(1,) * 4))
        self.assertEqual(result["rho_status"], "below_detection_limit")
        self.assertIsNone(result["rho_difference"])
        self.assertIsNone(result["rho_significant"])
        self.assertIsNotNone(result["rho_candidate_difference"])

    def test_real_metrics_flow_to_aggregation_and_unavailable_summary(self):
        rows = []
        for i in range(4):
            for j in range(2):
                P, N = np.zeros(37), np.zeros(37)
                P[1], P[12], N[12] = 5, 3, 1
                rows.append({"model_id": "a", "partition": "near-target",
                             "structure_id": f"s{i}", "path_id": f"p{j}",
                             **curve_metrics(P, N, K=4, plateau_band=(20, 35))})
        summary = aggregate_curves(rows)[0]
        self.assertEqual(summary["E_ci"], (3, 3))
        self.assertEqual(summary["rho"], .25)
        rows[0].update(curve_metrics(P, np.zeros(37), K=4, plateau_band=(20, 35)))
        self.assertEqual(aggregate_curves(rows)[0]["reason"], "noise_not_estimated")


if __name__ == "__main__":
    unittest.main()
