
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import h5py  # noqa: F401
except ModuleNotFoundError:
    score = None
else:
    import evaluation.smoothness.score as score


@unittest.skipUnless(score is not None, "requires the DeepH h5py environment")
class ScoreMetadataTests(unittest.TestCase):
    @unittest.skipUnless(score is not None, "requires the DeepH h5py environment")
    def test_directional_summary_separates_tangent_and_radial_reliability(self) -> None:
        details = []
        for index in range(8):
            details.append({"partition": "full_canonical", "direction": "tangent_1" if index % 2 == 0 else "tangent_2", "reliable": "true", "response_norm": "3.0", "snr": "100"})
        for index in range(4):
            details.append({"partition": "full_canonical", "direction": "radial", "reliable": "false" if index == 0 else "true", "response_norm": "0.03", "snr": "2" if index == 0 else "20"})
        summary = score.directional_summary(details)
        self.assertEqual(summary["tangent_points"], 8)
        self.assertEqual(summary["unreliable_tangent_points"], 0)
        self.assertEqual(summary["radial_points"], 4)
        self.assertEqual(summary["unreliable_radial_points"], 1)
        self.assertEqual(summary["unreliable_points"], 1)
        self.assertEqual(summary["radial_sensitivity_status"], "noise_limited")
        self.assertEqual(summary["radial_response_norm_min"], "3.000000000e-02")

    def test_short_run_uses_read_only_home_index_even_if_shared_config_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            home = root / "home"
            shared = root / "share"
            index = home / "CrI3" / "runs-v3.csv"
            index.parent.mkdir(parents=True)
            with index.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("run_id", "runtime_id", "budget", "val_mae"))
                writer.writeheader()
                writer.writerow({"run_id": "basis-bessel-c3", "runtime_id": "short", "budget": "44000", "val_mae": "1e-4"})
            (shared / "CrI3" / "runs-v3" / "basis-bessel-c3").mkdir(parents=True)
            old = os.environ.get("SMOOTHNESS_SKIP_INDEX_REFRESH")
            os.environ["SMOOTHNESS_SKIP_INDEX_REFRESH"] = "1"
            try:
                with patch.object(score, "ROOT", home), patch.object(score, "SHARE_ROOT", shared), patch.object(score.subprocess, "run") as refresh:
                    metadata = score.run_metadata("CrI3", "basis-bessel-c3")
                self.assertEqual(metadata["runtime_id"], "short")
                refresh.assert_not_called()
            finally:
                if old is None:
                    os.environ.pop("SMOOTHNESS_SKIP_INDEX_REFRESH", None)
                else:
                    os.environ["SMOOTHNESS_SKIP_INDEX_REFRESH"] = old


if __name__ == "__main__":
    unittest.main()
