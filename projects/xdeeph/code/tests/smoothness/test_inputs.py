"""Geometry checks for distribution-scaled magnetic-moment perturbations."""

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import unittest
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from evaluation.smoothness.inputs import MAIN_METRIC, benchmark_direction_states, graph_fields, metric_metadata, npy_bytes, profile_states, rotate, to_cartesian, verify_profile, resolve_tangent_angles


class PerturbationGeometryTests(unittest.TestCase):
    def test_override_changes_only_tangent_and_preserves_default(self):
        m = np.array([[1., 3., 49., 23.], [1., 2., 71., 12.]])
        default = profile_states(m, 0, 's', .4)
        explicit = profile_states(m, 0, 's', .4, tangent_step_multipliers=(.1, .25, .5))
        scaled = profile_states(m, 0, 's', .4, tangent_step_multipliers=(.025, .0625, .125))
        for a, b, c in zip(default, explicit, scaled):
            np.testing.assert_array_equal(a['magmom'], b['magmom'])
            self.assertEqual(a['absolute_step'], b['absolute_step'])
            if a['mode'] != 'rotation':
                self.assertEqual(a['state_id'], c['state_id'])
                np.testing.assert_array_equal(a['magmom'], c['magmom'])
            else:
                self.assertAlmostEqual(c['absolute_step'], a['absolute_step'] / 4)
                np.testing.assert_array_equal(c['magmom'][1:], m[1:])
                self.assertAlmostEqual(np.linalg.norm(to_cartesian(c['magmom'])[0]), 3., places=12)
        self.assertIn('s0p0625', scaled[11]['state_id'])

    def test_invalid_overrides_and_ni_default(self):
        self.assertEqual(resolve_tangent_angles('NiBr2', None), (5., 10., 20.))
        self.assertEqual(resolve_tangent_angles('NiBr2', '20,40,80'), (20., 40., 80.))
        m = np.array([[1., 3., 90., 0.]])
        for levels in ((1, 2), (1, 1, 2), (3, 2, 1), (0, 1, 2), (1, 2, float('nan')), (1, 2, float('inf'))):
            with self.assertRaises(ValueError):
                profile_states(m, 0, 's', .1, tangent_step_multipliers=levels)
        with self.assertRaises(ValueError):
            profile_states(m, 0, 's', .1, (5, 10, 20), tangent_step_multipliers=(.1, .25, .5))
        with self.assertRaises(ValueError):
            resolve_tangent_angles('NiBr2', '20,40,180')
        tiny_angles = profile_states(m, 0, 's', .1, (1.001, 1.002, 1.003))
        self.assertEqual(len({r['state_id'] for r in tiny_angles}), 21)

    def test_chord_boundary_and_nonfinite(self):
        v, t = np.array([1., 0., 0.]), np.array([0., 1., 0.])
        value, _ = rotate(v, t, 2., 1)
        self.assertAlmostEqual(np.linalg.norm(value - v), 2.)
        for chord in (2.00001, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                rotate(v, t, chord, 1)

    def test_metric_protocol_uses_tangent_as_primary(self) -> None:
        metadata = metric_metadata()
        self.assertEqual(MAIN_METRIC, "se_tangent")
        self.assertEqual(metadata["main_metric"], "se_tangent")
        self.assertIn("2 tangent directions", metadata["main_aggregation"])
        self.assertIn("se_radial", metadata["diagnostic_metrics"])
        self.assertEqual(metadata["formal_metrics"]["s_radial"]["name"], "Magnetic Response Gain")
        self.assertEqual(metadata["formal_metrics"]["s_radial"]["direction"], "descriptive_only")
        self.assertIn("never rank", metadata["formal_metrics"]["s_radial"]["ranking"])

    def test_graph_fields_require_overlap_only_for_hswithm(self) -> None:
        self.assertNotIn("overlap", graph_fields("HwithM"))
        self.assertIn("overlap", graph_fields("HSwithM"))

    def test_hswithm_profile_preserves_overlap(self) -> None:
        magmom = np.asarray([[1.0, 3.0, 90.0, 0.0]], dtype=np.float32)
        arrays = {
            "structure_id": np.asarray("source"),
            "lattice": np.eye(3),
            "x": np.asarray([28]),
            "pos": np.zeros((1, 3)),
            "edge_index": np.asarray([[0], [0]]),
            "edge_attr": np.zeros((1, 4)),
            "edge_key": np.zeros((1, 5), dtype=np.int64),
            "label": np.zeros((1, 1), dtype=np.complex64),
            "shape_mask": np.ones((1, 1), dtype=bool),
            "mask": np.ones((1, 1), dtype=bool),
            "magmom": magmom,
            "overlap": np.asarray([[1.0]], dtype=np.float32),
        }
        record = {
            "profile": "zero",
            "state_id": "source__zero-a",
            "magmom": magmom.copy(),
            "source_arrays": arrays,
            "target_index": 0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "graph.npz"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("__num_graphs__.npy", npy_bytes(np.asarray(1)))
                for field in graph_fields("HSwithM"):
                    value = np.asarray(record["state_id"]) if field == "structure_id" else arrays[field]
                    archive.writestr(f"0:{field}.npy", npy_bytes(value))
            verify_profile(path, [record], graph_fields("HSwithM"))

    def test_tangent_rodrigues_rotation_preserves_norm_and_chord(self) -> None:
        vector = np.asarray([3.0, 0.0, 0.0])
        tangent = np.asarray([0.0, 1.0, 0.0])
        rotated, _ = rotate(vector, tangent, chord=0.4, sign=1)
        self.assertAlmostEqual(np.linalg.norm(rotated), np.linalg.norm(vector), places=12)
        self.assertAlmostEqual(np.linalg.norm(rotated - vector), 0.4, places=12)

    def test_tangent_rotation_rejects_impossible_chord(self) -> None:
        with self.assertRaises(ValueError):
            rotate(np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 1.0, 0.0]), chord=2.1, sign=1)

    def test_angle_window_uses_exact_endpoint_chord(self) -> None:
        vector = np.asarray([[1.0, 2.0, 90.0, 0.0]])
        states = profile_states(vector, target=0, source_id="angle", sigma_m=0.001, tangent_angles_deg=(10.0, 20.0, 30.0))
        tangent = [state for state in states if state["direction"] == "tangent_1" and state["sign"] == 1]
        self.assertEqual([state["step_multiplier"] for state in tangent], [10.0, 20.0, 30.0])
        for state in tangent:
            angle = np.deg2rad(float(state["step_multiplier"]))
            expected = 2.0 * 2.0 * np.sin(angle / 2.0)
            self.assertAlmostEqual(float(state["absolute_step"]), expected, places=12)
            self.assertAlmostEqual(np.linalg.norm(to_cartesian(state["magmom"])[0]), 2.0, places=12)

    def test_profile_uses_three_zero_and_eighteen_perturbation_states(self) -> None:
        magmom = np.asarray([[1.0, 3.0, 90.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        original = to_cartesian(magmom)[0]
        states = profile_states(magmom, target=0, source_id="sample", sigma_m=0.4)
        zero = [state for state in states if state["profile"] == "zero"]
        perturbations = [state for state in states if state["profile"] == "perturbations"]
        self.assertEqual(len(zero), 3)
        self.assertEqual(len(perturbations), 18)
        for state in perturbations:
            changed = to_cartesian(state["magmom"])[0]
            self.assertAlmostEqual(np.linalg.norm(changed - original), state["actual_delta"], places=10)
            if state["mode"] == "rotation":
                self.assertAlmostEqual(np.linalg.norm(changed), np.linalg.norm(original), places=10)

    def test_benchmark_direction_states_cover_full_and_local_paths(self) -> None:
        magmom = np.asarray([[1.0, 3.0, 90.0, 0.0]])
        states = benchmark_direction_states(magmom, 0, "sample")
        self.assertEqual(len(states), 109)
        self.assertEqual(sum(state["profile"] == "full_rotation" for state in states), 73)
        self.assertEqual(sum(state["profile"] == "local_tangent" for state in states), 36)
        self.assertTrue(all(np.isclose(np.linalg.norm(to_cartesian(state["magmom"])[0]), 3.0) for state in states))
