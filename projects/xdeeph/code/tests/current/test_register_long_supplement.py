import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import register_long_supplement as supplement
from evaluation.v3_gated_evaluation import checkpoint_digest


class LongSupplementTests(unittest.TestCase):
    def test_paired_checkpoint_uses_existing_digest_and_rejects_empty_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "model"
            for kind in ("params", "states"):
                payload = model / kind / "best.pytree/epoch_12/default/payload"
                payload.parent.mkdir(parents=True)
                payload.write_bytes(kind.encode())
            (model / "train.toml").write_text("[model]\n")
            (model / "variables.json").write_text("{}")
            self.assertEqual(supplement.checkpoint_info(model), (12, checkpoint_digest(model, 12)))
            (model / "states/best.pytree/epoch_12/default/payload").unlink()
            with self.assertRaisesRegex(ValueError, "paired checkpoint payload"):
                supplement.checkpoint_info(model)

    def test_completed_training_registers_distinct_material_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / "models.json"
            registry.write_text(json.dumps({"models": {}, "aliases": {}}))
            for material, run_id, basis_type, basis_num in supplement.TARGETS:
                model = root / "runs" / material / run_id / "outputs/2026-10-02/model"
                model.mkdir(parents=True)
                (model.parent / "deepx.log").write_text("Val-Loss 1.0\n[done] Training completed!\n")
                (model / "train.toml").write_text(
                    f'[model.advanced]\nbasis_type = "{basis_type}"\nbasis_num = {basis_num}\n'
                    '[process.train.scheduler]\nwcd_decay_steps = 202000\n'
                    '[data.dataloader]\nbatch_size = 1\n[system]\nrandom_seed = 42\n'
                )
            with patch.multiple(supplement, ROOT=root, REGISTRY=registry, CONTROL=root), \
                    patch.object(supplement, "checkpoint_info", return_value=(100, "digest")):
                registered = supplement.register()
                self.assertEqual(len(registered), 5)
                for alias, key in registered.items():
                    data = json.loads(registry.read_text())
                    self.assertEqual(data["aliases"][alias], [key])
                    self.assertEqual(data["aliases"][key], [key])
                    self.assertEqual(data["models"][key]["validation_mae"], 1.0)
                first = next((root / "runs").glob("*/*/outputs/*/deepx.log"))
                first.write_text("Val-Loss 1.0\n")
                before = registry.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "not complete"):
                    supplement.register()
                self.assertEqual(registry.read_bytes(), before)

    def test_submit_uses_single_model_roots_and_records_pipeline_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = {"CrI3": ["b12-long"], "NiBr2": ["b12-long", "b20-long"]}
            for material, run_ids in runs.items():
                for run_id in run_ids:
                    directory = root / "results" / material / "se-taylor-v1" / run_id
                    directory.mkdir(parents=True)
                    (directory / "pipeline-jobs.json").write_text('{"start_controller": "123"}')
            with patch.multiple(supplement, ROOT=root, CONTROL=root), \
                    patch.object(supplement.subprocess, "run") as submit:
                jobs = supplement.submit_scoring(runs)
            self.assertEqual(len(jobs), 3)
            for call in submit.call_args_list:
                command = call.args[0]
                self.assertEqual(command[0], "/share/lws/environments/deeph/bin/python")
                material, run_id = command[3:5]
                self.assertEqual(command[6], str(root / "results" / material / "se-taylor-v1" / run_id))
                self.assertEqual(command[-1], "--long")


if __name__ == "__main__":
    unittest.main()
