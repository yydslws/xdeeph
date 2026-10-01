
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import training.submit_basis_size_training as scan


CONFIG = '''[system]
random_seed = 42

[model.advanced]
basis_type = "gaussian"
basis_num = {basis_num}
net_irreps = "4x0e"
num_blocks = 2

[data.dataloader]
batch_size = 1

[process.train.optimizer]
init_learning_rate = 0.001
muon_beta = 0.999

[process.train.scheduler]
wcd_warmup_steps = 1000
wcd_decay_steps = 44000
'''


class CapacityScanTests(unittest.TestCase):
    def test_zero_and_explicit_128_have_same_signature(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zero = root / "zero.toml"
            explicit = root / "explicit.toml"
            zero.write_text(CONFIG.format(basis_num=0), encoding="utf-8")
            explicit.write_text(CONFIG.format(basis_num=128), encoding="utf-8")
            self.assertEqual(scan.config_signature(zero), scan.config_signature(explicit))

    def test_default_candidate_keeps_zero_raw_value(self) -> None:
        with patch("run_management.experiment_manager.load_basis_size_candidates", return_value=[{"family": "gaussian", "basis_type": "gaussian", "label": "default128", "basis_num": 0}]):
            defaults = [candidate for candidate in scan.candidates() if candidate.label == "default128"]
        self.assertEqual({candidate.basis_num for candidate in defaults}, {0})

    def test_completed_equivalent_run_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = root / "runs" / "CrI3" / "runs-v3"
            target = runs / "capacity-scan-gaussian-default128"
            trained = runs / "wide-blocks-5"
            for directory in (target, trained):
                (directory / "logs").mkdir(parents=True)
            target.joinpath("config.toml").write_text(CONFIG.format(basis_num=0), encoding="utf-8")
            trained.joinpath("config.toml").write_text(CONFIG.format(basis_num=128), encoding="utf-8")
            trained.joinpath("logs/slurm-1.out").write_text("[done] Training completed!", encoding="utf-8")
            candidate = scan.Candidate("CrI3", "wide-blocks-5", "gaussian", "default128", 0)
            with patch.object(scan, "ROOT", root):
                self.assertEqual(scan.equivalent_completed_run(candidate, target), "reused:wide-blocks-5:done")

    def test_changed_optimizer_is_not_equivalent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.toml", root / "second.toml"
            first.write_text(CONFIG.format(basis_num=0))
            second.write_text(CONFIG.format(basis_num=128).replace("muon_beta = 0.999", "muon_beta = 0.99"))
            self.assertNotEqual(scan.config_signature(first), scan.config_signature(second))

    def test_active_target_is_reused_before_storage_or_sbatch(self):
        candidate = scan.Candidate("CrI3", "wide", "gaussian", "n96", 96)
        with patch.object(scan, "active_job", return_value="14725"), patch.object(scan.subprocess, "run") as run:
            self.assertEqual(scan.submit(candidate, Path("/share/lws/projects/xdeeph/runs/CrI3/runs-v3/capacity-scan-gaussian-n96")), "14725")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
