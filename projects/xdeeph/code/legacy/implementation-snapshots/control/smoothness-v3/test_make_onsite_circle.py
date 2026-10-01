import argparse
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_onsite_circle


def npy_bytes(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def write_array(archive: zipfile.ZipFile, name: str, value: np.ndarray) -> None:
    archive.writestr(name, npy_bytes(value))


class OnsiteCircleInputTests(unittest.TestCase):
    def test_prepare_preserves_static_metadata_and_rebuilds_dynamic_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            root.mkdir()
            (root / "infer.toml").write_text("existing config", encoding="utf-8")
            source = Path(temporary) / "source.npz"
            static = {
                "__info__:elements_orbital_map.npy": np.asarray([[26, 5]], dtype=np.int64),
                "__info__:elements_fitting_map.npy": np.asarray([[26, 0]], dtype=np.int64),
                "__info__:common_orbital_num.npy": np.asarray([5], dtype=np.int64),
                "__info__:common_orbital_types.npy": np.asarray([1], dtype=np.int64),
                "__info__:common_fitting_num.npy": np.asarray([1], dtype=np.int64),
                "__info__:common_fitting_types.npy": np.asarray([0], dtype=np.int64),
                "__info__:dtype.npy": np.asarray("float32"),
                "__info__:graph_type.npy": np.asarray("HwithM"),
                "__info__:magmom_mean.npy": np.asarray([0.0], dtype=np.float32),
                "__info__:magmom_std.npy": np.asarray([1.0], dtype=np.float32),
                "__info__:spinful.npy": np.asarray(True),
            }
            arrays = {
                "structure_id": np.asarray("63_10"), "lattice": np.eye(3, dtype=np.float32),
                "x": np.asarray([26], dtype=np.int64), "pos": np.zeros((1, 3), dtype=np.float32),
                "edge_index": np.asarray([[0], [0]], dtype=np.int64), "edge_attr": np.asarray([[0.0]], dtype=np.float32),
                "edge_key": np.asarray([[0, 0, 0, 0, 0]], dtype=np.int64), "label": np.zeros((1, 1), dtype=np.float32),
                "shape_mask": np.ones((1, 1), dtype=bool), "mask": np.ones((1, 1), dtype=bool),
                "magmom": np.asarray([[0.0, 1.0, 90.0, 0.0]], dtype=np.float32),
            }
            with zipfile.ZipFile(source, "w") as archive:
                for name, value in static.items():
                    write_array(archive, name, value)
                write_array(archive, "__num_graphs__.npy", np.asarray(1, dtype=np.int64))
                write_array(archive, "__info__:all_structure_id.npy", np.asarray(["63_10"]))
                write_array(archive, "__info__:dataset_name.npy", np.asarray("source"))
                write_array(archive, "__info__:node_num_list.npy", np.asarray([1], dtype=np.int64))
                write_array(archive, "__info__:edge_num_list.npy", np.asarray([1], dtype=np.int64))
                write_array(archive, "__info__:structure_num.npy", np.asarray(1, dtype=np.int64))
                for field, value in arrays.items():
                    write_array(archive, f"0:{field}.npy", value)
            args = argparse.Namespace(root=root, source_cache=source, structure_id="63_10", target_index=0, step=10, model_id="model")
            make_onsite_circle.prepare(args)
            graph = root / "inputs" / "graph" / "CrI3-onsite-circle.infer-HwithM.memory.npz"
            with zipfile.ZipFile(graph) as archive:
                names = set(archive.namelist())
                self.assertTrue(set(static).issubset(names))
                self.assertEqual(np.load(io.BytesIO(archive.read("__num_graphs__.npy"))), 37)
                self.assertEqual(np.load(io.BytesIO(archive.read("__info__:structure_num.npy"))), 37)
                self.assertEqual(str(np.load(io.BytesIO(archive.read("__info__:dataset_name.npy")))), make_onsite_circle.DATASET_NAME)
                self.assertEqual(np.load(io.BytesIO(archive.read("36:structure_id.npy"))), "onsite-circle-360")


if __name__ == "__main__":
    unittest.main()
