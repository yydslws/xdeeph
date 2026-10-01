import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).with_name("selected_long_training.py")
spec = importlib.util.spec_from_file_location("selected_long_training", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


class SelectedLongTrainingTests(unittest.TestCase):
    def test_submit_script_is_shared_and_fixed_to_node_10(self) -> None:
        text = module.submit_text("CrI3", "basis-gaussian-n32", Path("/share/lws/projects/xdeeph/runs/CrI3/runs-v3/basis-gaussian-n32-long"))
        self.assertIn("--nodelist=qdd10nb24a10g1", text)
        self.assertIn("--mem=48G", text)
        self.assertIn("/share/lws/environments/deeph/bin/deeph", text)
        self.assertNotIn("/home/lws", text)

    def test_config_preserves_basis_and_sets_long_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            short = root / "results" / "CrI3" / "evaluations-v3" / "basis-short-rerun-20260927" / "runs" / "basis-gaussian-n32"
            reference = root / "runs" / "CrI3" / "runs-v3" / "wide-batch-4-long"
            short.mkdir(parents=True)
            reference.mkdir(parents=True)
            (short / "config.toml").write_text('[data]\ninputs_dir = "/home/lws/workdir/xDeepH/CrI3"\noutputs_dir = "/tmp/out"\n\n[model.advanced]\nbasis_type = "gaussian"\nbasis_num = 32\n\n[process.train]\nmax_epoch = 10000\n\n[process.train.scheduler]\nwcd_warmup_steps = 1000\nwcd_decay_steps = 44000\n\nnote = "short"\n', encoding="utf-8")
            (reference / "config.toml").write_text('[process.train]\nmax_epoch = 10000\n\n[process.train.scheduler]\nwcd_warmup_steps = 4000\nwcd_decay_steps = 202000\n', encoding="utf-8")
            destination = root / "runs" / "CrI3" / "runs-v3" / "basis-gaussian-n32-long"
            with patch.object(module, "SHORT_ROOT", root / "results"), patch.object(module, "PROJECT", root), patch.object(module, "RUN_ROOT", root / "runs"):
                text = module.config_for("CrI3", "basis-gaussian-n32", reference / "config.toml", destination)
            self.assertIn('basis_num = 32', text)
            self.assertIn('wcd_warmup_steps = 4000', text)
            self.assertIn('wcd_decay_steps = 202000', text)
            self.assertNotIn('/home/lws', text)


if __name__ == "__main__":
    unittest.main()
