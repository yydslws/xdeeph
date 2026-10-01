
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import csv
import tempfile
import unittest
from pathlib import Path

from evaluation.basis_size_metrics import formal_summary, statistics
from run_management.experiment_manager import write_json
from analysis.build_basis_size_summary import response_summary, sync


class CapacitySyncTests(unittest.TestCase):
    def test_formal_statistics_preserve_mean_and_ignore_radial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"metric_version": "se-taylor-v1"})
            (root / "results.csv").write_text(
                "model_id,status,se_tangent\nm,done,0.2\n"
            )
            (root / "metrics-detail.csv").write_text(
                "model_id,structure_id,direction,partition,se\n"
                "m,s1,tangent_1,full_canonical,0.1\n"
                "m,s2,tangent_2,full_canonical,0.3\n"
                "m,s1,radial,full_canonical,9\n"
                "m,s1,tangent_1,onsite,8\n"
            )
            result = formal_summary(root, "m")
            self.assertEqual(result["mean"], 0.2)
            self.assertEqual(result["median"], 0.2)
            self.assertAlmostEqual(result["p90"], 0.28)
            self.assertEqual(result["worst_structure"], "s2")
            write_json(
                root / "manifest.json",
                {"metric_version": "directional-response-benchmark-v2"},
            )
            self.assertEqual(formal_summary(root, "m"), {})

    def test_missing_direction_is_not_a_formal_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "manifest.json",
                {
                    "metric_version": "se-taylor-v1",
                    "structures": [{"structure_id": "s1"}],
                },
            )
            (root / "results.csv").write_text(
                "model_id,status,se_tangent\nm,done,0.1\n"
            )
            (root / "metrics-detail.csv").write_text(
                "model_id,structure_id,direction,partition,se\nm,s1,tangent_1,full_canonical,0.1\n"
            )
            self.assertEqual(formal_summary(root, "m"), {})

    def test_sync_keeps_unavailable_manifest_candidates_and_exports_four_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            lifecycle = project / "control" / "lifecycle"
            root = project / "results" / "diagnostic"
            model = "capacity-scan-gaussian-n96"
            write_json(
                project / "experiments/basis-size-comparison-20260929/manifest.json",
                {
                    "candidates": [
                        {
                            "material": "CrI3",
                            "family": "gaussian",
                            "label": "n96",
                            "basis_num": 96,
                            "run_id": model,
                        },
                        {
                            "material": "CrI3",
                            "family": "gaussian",
                            "label": "default128",
                            "basis_num": None,
                            "run_id": "capacity-scan-gaussian-default128",
                        },
                    ]
                },
            )
            write_json(
                root / "models" / model / "response_curves.json",
                {
                    "curves": [
                        {
                            "profile": "full_rotation",
                            "structure_id": "s1",
                            "partition": "full",
                            "angle_deg": 0,
                            "amplitude": 1.0,
                        },
                        {
                            "profile": "full_rotation",
                            "structure_id": "s1",
                            "partition": "full",
                            "angle_deg": 10,
                            "amplitude": 3.0,
                        },
                        {
                            "profile": "local_tangent",
                            "partition": "full",
                            "angle_deg": 0,
                            "amplitude": 90.0,
                        },
                    ]
                },
            )
            self.assertEqual(response_summary(root, model)["full"], statistics([1, 3]))
            result = sync(root, "CrI3", lifecycle)
            self.assertEqual(result["current_runs"], 2)
            self.assertEqual(result["formal_available"], 0)
            with (project / "results/summaries/basis-size-comparison/CrI3.csv").open(
                newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                {row["pareto_status"] for row in rows}, {"metric_unavailable"}
            )
            figures = project / "results/summaries/basis-size-comparison/CrI3/figures"
            self.assertEqual(len(list(figures.rglob("*.png"))), 4)
            self.assertEqual(len(list(figures.rglob("*.csv"))), 4)
            self.assertEqual(len(list(figures.rglob("*.json"))), 4)
            self.assertFalse((root / "figures").exists())
            self.assertFalse((root / "lifecycle_sync.json").exists())


if __name__ == "__main__":
    unittest.main()
