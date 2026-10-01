
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import evaluation.smoothness.benchmark_score as benchmark_score
import evaluation.smoothness.score as formal_score
import evaluation.v3_gated_evaluation as campaign
from evaluation.smoothness.benchmark_score import profile_values, score
from evaluation.smoothness.inputs import npy_bytes


class BenchmarkScoreIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.make_fixture(self.root)

    def test_synthetic_packed_hdf5_produces_curves_and_report(self):
        result = score("CrI3", "run", self.root)
        self.assertEqual(result["status"], "complete")
        self.assertTrue((self.root / "response-curves.json").is_file())
        self.assertTrue((self.root / "report.json").is_file())

    def test_profiles_scan_outputs_and_open_graph_once(self):
        manifest = json.loads((self.root / "manifest.json").read_text())
        with patch.object(benchmark_score, "prediction_index", wraps=formal_score.prediction_index) as index, \
                patch.object(benchmark_score.zipfile, "ZipFile", wraps=zipfile.ZipFile) as archive, \
                patch.object(benchmark_score, "unpack", wraps=formal_score.unpack) as unpack:
            values = profile_values(self.root, "run", manifest, "full_rotation")
        self.assertEqual(len(values["s"]), 73)
        self.assertEqual(index.call_count, 1)
        self.assertEqual(archive.call_count, 1)
        self.assertEqual(unpack.call_count, 73)

    def test_shared_predictions_produce_identical_scores_without_rereading(self):
        reference = score("CrI3", "run", self.root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        profiles = {name: profile_values(self.root, "run", manifest, name)
                    for name in ("full_rotation", "local_tangent")}
        with patch.object(benchmark_score, "profile_values", side_effect=AssertionError("Unexpected reread")):
            actual = score("CrI3", "run", self.root, profiles=profiles)
            quality = campaign.directional_quality({"model_id": "run"}, self.root,
                                                  benchmark_score, formal_score, profiles=profiles)
        self.assertEqual(reference, actual)
        self.assertEqual(quality["coverage"], "complete")
        self.assertEqual(quality["hermitian_check"], "passed")
        self.assertEqual(quality["zero_noise"]["worst"], 0)

    def test_output_index_preserves_newest_selection_and_refreshes_per_run(self):
        original = self.root / "jobs/run/full_rotation/outputs/s0/hamiltonian_pred.h5"
        index = formal_score.prediction_index(self.root, "run", "full_rotation")
        newer = self.root / "jobs/run/full_rotation/outputs/new/s0/hamiltonian_pred.h5"
        newer.parent.mkdir(parents=True)
        shutil.copyfile(original, newer)
        modified = original.stat().st_mtime_ns + 1_000_000_000
        os.utime(newer, ns=(modified, modified))
        with patch.object(formal_score, "prediction_index", side_effect=AssertionError("Unexpected scan")):
            self.assertEqual(formal_score.output_h5(self.root, "run", "full_rotation", "s0", index), original)
            with self.assertRaises(FileNotFoundError):
                formal_score.output_h5(self.root, "run", "full_rotation", "missing", index)
        self.assertEqual(formal_score.output_h5(self.root, "run", "full_rotation", "s0"), newer)

    def test_missing_prediction_still_fails(self):
        (self.root / "jobs/run/full_rotation/outputs/s0/hamiltonian_pred.h5").unlink()
        manifest = json.loads((self.root / "manifest.json").read_text())
        with self.assertRaises(FileNotFoundError):
            profile_values(self.root, "run", manifest, "full_rotation")

    def test_hermitian_check_is_preserved(self):
        prediction = self.root / "jobs/run/full_rotation/outputs/s0/hamiltonian_pred.h5"
        with h5py.File(prediction, "r+") as handle:
            handle["entries"][1] = 3.0
        manifest = json.loads((self.root / "manifest.json").read_text())
        with self.assertRaisesRegex(RuntimeError, "Hermitian check failed"):
            profile_values(self.root, "run", manifest, "full_rotation")

    def test_edge_alignment_check_is_preserved(self):
        prediction = self.root / "jobs/run/full_rotation/outputs/s0/hamiltonian_pred.h5"
        with h5py.File(prediction, "r+") as handle:
            handle["atom_pairs"][0, 0] = 1
        manifest = json.loads((self.root / "manifest.json").read_text())
        with self.assertRaisesRegex(RuntimeError, "atom_pairs != edge_key"):
            profile_values(self.root, "run", manifest, "full_rotation")

    @staticmethod
    def make_fixture(root):
        graph_root = root / "inputs" / "full_rotation" / "graph"
        graph_root.mkdir(parents=True)
        edge_index = np.asarray([[0, 1], [1, 0]], dtype=np.int64)
        edge_attr = np.asarray([[1.0], [1.0]], dtype=np.float64)
        edge_key = np.asarray([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]], dtype=np.int64)
        shape_mask = np.ones((2, 1, 1), dtype=bool)
        mask = np.ones((2, 1, 1), dtype=bool)
        full_records = [{"state_id": f"s{i}", "structure_id": "s", "path_id": "full", "angle_deg": float(i * 5)} for i in range(73)]
        local_records = [{"state_id": f"l{i}", "structure_id": "s", "path_id": "az0", "angle_deg": angle} for i, angle in enumerate((0, -20, -10, -5, -2.5, 2.5, 5, 10, 20))]
        graph_paths = {}
        for profile, records in (("full_rotation", full_records), ("local_tangent", local_records)):
            graph_path = graph_root / f"{profile}.npz"
            graph_paths[profile] = graph_path
            with zipfile.ZipFile(graph_path, "w") as archive:
                archive.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(records))))
                for i, record in enumerate(records):
                    for name, value in (("edge_index", edge_index), ("edge_attr", edge_attr), ("edge_key", edge_key), ("shape_mask", shape_mask), ("mask", mask)):
                        archive.writestr(f"{i}:{name}.npy", npy_bytes(value))
        manifest = {"protocol_id": "directional-response-v1", "material": "CrI3", "profiles": {
            "full_rotation": {"graph_path": str(graph_paths["full_rotation"]), "records": full_records},
            "local_tangent": {"graph_path": str(graph_paths["local_tangent"]), "records": local_records}}, "structures": [{"structure_id": "s"}]}
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for profile, records in (("full_rotation", full_records), ("local_tangent", local_records)):
            for record in records:
                destination = root / "jobs" / "run" / profile / "outputs" / record["state_id"]
                destination.mkdir(parents=True)
                value = 1.0 + 0.01 * np.sin(np.deg2rad(float(record["angle_deg"])))
                path = destination / "hamiltonian_pred.h5"
                with h5py.File(path, "w") as handle:
                    handle.create_dataset("atom_pairs", data=edge_key)
                    handle.create_dataset("entries", data=np.asarray([value, value]))
                    handle.create_dataset("chunk_boundaries", data=np.asarray([0, 1, 2]))
                    handle.create_dataset("chunk_shapes", data=np.asarray([[1, 1], [1, 1]]))


if __name__ == "__main__":
    unittest.main()
