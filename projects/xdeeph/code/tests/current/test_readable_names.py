import tempfile
import unittest
from pathlib import Path

from run_management.experiment_manager import experiment_path, write_json


class ReadableNameTests(unittest.TestCase):
    def test_historical_experiment_id_resolves_without_changing_scientific_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "control/mappings/experiment-id-aliases.json", {
                "capacity-scan-20260929": "basis-size-comparison-20260929",
                "cri3-capacity-scan-20260929": "basis-size-comparison-20260929",
            })
            path = root / "experiments/basis-size-comparison-20260929/experiment.json"
            write_json(path, {"experiment_id": "capacity-scan-20260929"})
            before = path.read_bytes()
            self.assertEqual(experiment_path(root, "capacity-scan-20260929"), path)
            self.assertEqual(experiment_path(root, "cri3-capacity-scan-20260929"), path)
            self.assertEqual(path.read_bytes(), before)
