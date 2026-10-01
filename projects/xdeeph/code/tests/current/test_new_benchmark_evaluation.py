
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.directional_benchmark_report import write_stability_and_pareto
from analysis.directional_metric_benchmark import fourier_metrics, local_interpolation_error, local_smoothness_profile
from evaluation.submit_capacity_benchmark_scores import job_script


class NewBenchmarkEvaluationTests(unittest.TestCase):
    def test_protocol_uses_requested_interpolation_support(self):
        center = np.asarray([0.0])
        samples = {float(step): np.asarray([step**3]) for step in (-20, -10, -5, 5, 10, 20)}
        value, _ = local_interpolation_error(center, np.stack([samples[x] for x in (-20, -10, -5, 5, 10, 20)]), np.asarray([5.0, 10.0, 20.0]))
        self.assertLess(value, 1e-10)
        profile = local_smoothness_profile({float(step): np.asarray([step]) for step in (-20, -10, -5, -2.5, 2.5, 5, 10, 20)}, center)
        self.assertEqual(set(profile["derivative_consistency"]), {"5.0", "10.0"})

    def test_report_writes_bootstrap_and_pareto_without_composite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            aggregate = []
            for model, offset in (("a", 0.0), ("b", 1.0)):
                for structure in ("s1", "s2"):
                    for metric in ("taylor_residual", "derivative_consistency", "local_interpolation_error"):
                        rows.append({"model_id": model, "structure_id": structure, "metric": metric, "normalization": "response", "partition": "full", "value": 1.0 + offset, "direction_deg": "0"})
                        aggregate.append({"model_id": model, "metric": metric, "normalization": "response", "partition": "full", "scale_deg": "5", "median": 1.0 + offset})
            write_stability_and_pareto(root, rows, aggregate)
            self.assertTrue((root / "bootstrap_rank_intervals.csv").is_file())
            self.assertTrue((root / "pareto.csv").is_file())
            self.assertNotIn("score", (root / "pareto.csv").read_text())

    def test_score_job_is_pinned_and_uses_share_paths(self):
        script = job_script(Path("/share/lws/projects/xdeeph/results/test"), material="CrI3", model="capacity-scan-gaussian-n96")
        self.assertIn("#SBATCH --partition=gpu", script)
        self.assertIn("#SBATCH --nodelist=qdd10nb24a10g1", script)
        self.assertIn("#SBATCH --gres=gpu:1", script)
        self.assertIn("/share/lws/slurm", script)
        self.assertIn("/share/lws/environments/deeph/bin/python", script)
        self.assertIn("code/evaluation/directional_benchmark_score.py", script)
        report = job_script(Path("/share/lws/projects/xdeeph/results/test"), material="CrI3")
        self.assertIn("code/analysis/directional_benchmark_report.py", report)
        self.assertIn("code/analysis/sync_capacity_benchmark.py", report)

    def test_fourier_diagnostic_accepts_complex_hamiltonian(self):
        trajectory = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False))[:, None]
        result = fourier_metrics(trajectory)
        self.assertTrue(np.isfinite(result["spectral_entropy"]))


if __name__ == "__main__":
    unittest.main()
