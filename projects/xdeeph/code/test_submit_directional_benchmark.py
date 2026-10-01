import json
import tempfile
import unittest
from pathlib import Path

import submit_directional_benchmark as benchmark


RUN_CONFIG = '''[model.advanced]
basis_type = "{family}"
basis_num = {basis_num}
net_irreps = "4x0e"
num_blocks = 2
'''

MODEL_CONFIG = RUN_CONFIG


class DirectionalBenchmarkSourceTests(unittest.TestCase):
    def make_candidate(self, root: Path, *, family: str = "gaussian", basis_num: int = 0) -> benchmark.CapacityCandidate:
        run = root / "runs" / "CrI3" / "runs-v3" / "capacity-scan-gaussian-default128"
        output = run / "outputs" / "step" / "model"
        (output / "params" / "best.pytree").mkdir(parents=True)
        (output / "states" / "best.pytree").mkdir(parents=True)
        (run / "config.toml").write_text(RUN_CONFIG.format(family=family, basis_num=basis_num), encoding="utf-8")
        (run / "runtime.json").write_text(json.dumps({
            "runtime_id": "runtime-v3",
            "environment": "/home/lws/software/env/DeepH-pack-v3",
        }), encoding="utf-8")
        (output / "train.toml").write_text(MODEL_CONFIG.format(family=family, basis_num=basis_num), encoding="utf-8")
        (output / "variables.json").write_text(json.dumps({
            "basis_type": family,
            "basis_num": basis_num,
            "num_block": 2,
            "irreps_fea": "4x0e",
        }), encoding="utf-8")
        return benchmark.CapacityCandidate("CrI3", "capacity-scan-gaussian-default128", family, "default128", basis_num, run)

    def test_manifest_uses_absolute_capacity_grid_and_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"candidates": [
                {"material": "CrI3", "family": "gaussian", "label": "default128", "basis_num": None, "run_id": "capacity-scan-gaussian-default128", "path": str(root / "default")},
                {"material": "CrI3", "family": "bessel", "label": "n12", "basis_num": 12, "run_id": "capacity-scan-bessel-n12", "path": str(root / "n12")},
            ]}), encoding="utf-8")
            candidates = benchmark.load_capacity_candidates("CrI3", manifest)
            self.assertEqual([candidate.label for candidate in candidates], ["default128", "n12"])
            self.assertEqual(candidates[0].basis_num, 0)
            self.assertEqual(candidates[0].effective_basis_num, 128)

    def test_legacy_alias_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps({"candidates": [{
                "material": "CrI3", "family": "gaussian", "label": "n96", "basis_num": 96,
                "run_id": "basis-gaussian-c2", "path": temporary,
            }]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                benchmark.load_capacity_candidates("CrI3", manifest)

    def test_source_checkpoint_and_v3_runtime_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            candidate = self.make_candidate(Path(temporary))
            model, metadata = benchmark.validate_candidate(candidate)
            self.assertTrue(model.is_dir())
            self.assertEqual(metadata["runtime_id"], "runtime-v3")

            candidate.run_path.joinpath("runtime.json").write_text(json.dumps({"environment": "/home/lws/software/env/DeepH-pack-v2"}), encoding="utf-8")
            with self.assertRaises(benchmark.CandidateUnavailable):
                benchmark.validate_candidate(candidate)

    def test_checkpoint_metadata_mismatch_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            candidate = self.make_candidate(Path(temporary))
            variables = candidate.run_path / "outputs" / "step" / "model" / "variables.json"
            variables.write_text(json.dumps({"basis_type": "gaussian", "basis_num": 96, "num_block": 2, "irreps_fea": "4x0e"}), encoding="utf-8")
            with self.assertRaises(benchmark.CandidateUnavailable):
                benchmark.validate_candidate(candidate)

    def test_sbatch_resources_and_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "infer.sbatch"
            benchmark.write_sbatch(path, "CrI3", Path("/share/lws/projects/xdeeph/results/bench"), "capacity-scan-gaussian-n96", Path("/home/lws/software/env/DeepH-pack-v3/bin/deeph"))
            text = path.read_text(encoding="utf-8")
            self.assertIn("#SBATCH --partition=gpu", text)
            self.assertIn("#SBATCH --nodelist=qdd10nb24a10g1", text)
            self.assertIn("#SBATCH --gres=gpu:1", text)
            self.assertIn("/share/lws/slurm", text)
            self.assertIn("capacity-scan-gaussian-n96", text)


if __name__ == "__main__":
    unittest.main()
