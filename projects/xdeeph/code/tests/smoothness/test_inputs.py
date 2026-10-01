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

from evaluation.smoothness.inputs import MAIN_METRIC, benchmark_direction_states, graph_fields, metric_metadata, npy_bytes, profile_states, rotate, to_cartesian, verify_profile


class PerturbationGeometryTests(unittest.TestCase):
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
