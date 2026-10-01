
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import io
import sys
import tempfile
import unittest
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation.smoothness.infer import compatible_model, latest_model, preflight_profile, profile_graph_path, submit_text


def write_array(archive: zipfile.ZipFile, name: str, value: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    archive.writestr(name, buffer.getvalue())


class InferProfileTests(unittest.TestCase):
    def test_preflight_accepts_deeph_infer_graph_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary) / "inputs"
            dataset = "CrI3-magnetic-smoothness-zero"
            graph = inputs / "graph" / f"{dataset}.infer-HwithM.memory.npz"
            graph.parent.mkdir(parents=True)
            states = ["a__zero-a", "a__zero-b", "a__zero-c"]
            with zipfile.ZipFile(graph, "w") as archive:
                write_array(archive, "__num_graphs__.npy", np.asarray(len(states)))
                write_array(archive, "__info__:all_structure_id.npy", np.asarray(states))
            manifest = {
                "material": "CrI3", "graph_type": "HwithM",
                "graph_fields": [],
                "profiles": {"zero": {"input_dir": str(inputs), "dataset_name": dataset,
                    "graph_path": str(graph), "state_count": len(states),
                    "records": [{"state_id": state} for state in states]}},
            }
            self.assertEqual(profile_graph_path(manifest, "zero"), graph)
            self.assertEqual(preflight_profile(manifest, "CrI3", "zero"), graph)

    def test_preflight_rejects_training_graph_name(self) -> None:
        manifest = {"material": "CrI3", "graph_type": "HwithM", "profiles": {"zero": {
            "input_dir": "/tmp/inputs", "dataset_name": "screen", "graph_path": "/tmp/inputs/screen.train-HwithM.memory.npz",
            "state_count": 0, "records": []}}}
        with self.assertRaisesRegex(RuntimeError, "Infer graph path mismatch"):
            preflight_profile(manifest, "CrI3", "zero")

    def test_hswithm_preflight_requires_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary) / "inputs"
            dataset = "NiBr2-magnetic-smoothness-zero"
            graph = inputs / "graph" / f"{dataset}.infer-HSwithM.memory.npz"
            graph.parent.mkdir(parents=True)
            states = ["a__zero-a"]
            with zipfile.ZipFile(graph, "w") as archive:
                write_array(archive, "__num_graphs__.npy", np.asarray(1))
                write_array(archive, "__info__:all_structure_id.npy", np.asarray(states))
            manifest = {
                "material": "NiBr2", "graph_type": "HSwithM",
                "profiles": {"zero": {"input_dir": str(inputs), "dataset_name": dataset,
                    "graph_path": str(graph), "state_count": 1,
                    "records": [{"state_id": states[0]}]}},
            }
            with self.assertRaisesRegex(RuntimeError, "Missing required infer graph fields"):
                preflight_profile(manifest, "NiBr2", "zero")

    def test_hswithm_preflight_accepts_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary) / "inputs"
            dataset = "NiBr2-magnetic-smoothness-zero"
            graph = inputs / "graph" / f"{dataset}.infer-HSwithM.memory.npz"
            graph.parent.mkdir(parents=True)
            states = ["a__zero-a"]
            with zipfile.ZipFile(graph, "w") as archive:
                write_array(archive, "__num_graphs__.npy", np.asarray(1))
                write_array(archive, "__info__:all_structure_id.npy", np.asarray(states))
                write_array(archive, "0:overlap.npy", np.eye(1, dtype=np.float32))
            manifest = {
                "material": "NiBr2", "graph_type": "HSwithM",
                "graph_fields": ["overlap"],
                "profiles": {"zero": {"input_dir": str(inputs), "dataset_name": dataset,
                    "graph_path": str(graph), "state_count": 1,
                    "records": [{"state_id": states[0]}]}},
            }
            self.assertEqual(preflight_profile(manifest, "NiBr2", "zero"), graph)

    def test_submission_name_includes_material(self) -> None:
        text = submit_text("NiBr2", "irreps-wide", "zero", Path("/tmp/job"))
        self.assertIn("xDeepH-v3-smoothness-NiBr2-irreps-wide-zero", text)

    def test_latest_model_requires_verified_canonical_registry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "checkpoints/CrI3/basis-n32/model"
            (model / "params" / "best.pytree" / "epoch_1").mkdir(parents=True)
            (model / "states" / "best.pytree" / "epoch_1").mkdir(parents=True)
            registry = root / "control/bindings/checkpoints.json"
            registry.parent.mkdir(parents=True)
            registry.write_text(json.dumps({"aliases": {"CrI3/basis-n32": ["identity"]},
                "models": {"identity": {"status": "verified", "model_path": str(model)}}}))
            with patch("evaluation.smoothness.infer.PROJECT_ROOT", root):
                self.assertEqual(latest_model("CrI3", "basis-n32"), model)
                with self.assertRaises(RuntimeError):
                    latest_model("CrI3", "missing")

    def test_nibr2_compatibility_copy_adds_private_vr_focus_size(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "model"
            (model / "params" / "best.pytree" / "epoch_1").mkdir(parents=True)
            (model / "states" / "best.pytree" / "epoch_1").mkdir(parents=True)
            (model / "train.toml").write_text("[model.advanced]\nnet_irreps = \"x\"\n", encoding="utf-8")
            (model / "variables.json").write_text("{}", encoding="utf-8")
            with patch("evaluation.smoothness.infer.PROJECT_ROOT", Path(temporary)):
                compatible = compatible_model("NiBr2", "pilot", model)
            self.assertIn("vr_focus_size = 256", (compatible / "train.toml").read_text(encoding="utf-8"))
            self.assertNotIn("vr_focus_size", (model / "train.toml").read_text(encoding="utf-8"))
            self.assertNotEqual((model / "train.toml").stat().st_ino, (compatible / "train.toml").stat().st_ino)


if __name__ == "__main__":
    unittest.main()
