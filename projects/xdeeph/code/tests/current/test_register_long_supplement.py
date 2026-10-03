import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock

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
            from evaluation import submit_basis_size_smoothness as smoothness
            controller = Mock()
            with patch.multiple(supplement, ROOT=root, CONTROL=root), \
                    patch.object(smoothness, "configured_controller", return_value=controller), \
                    patch.object(smoothness, "controller_script", side_effect=lambda directory, *args: directory / "submit.sh"), \
                    patch.object(smoothness, "checked_submit", return_value="123") as submit:
                jobs = supplement.submit_scoring(runs)
            self.assertEqual(len(jobs), 3)
            for call in submit.call_args_list:
                directory, script = call.args
                self.assertEqual(script, directory / "submit.sh")
                self.assertEqual(jobs[f"{directory.parent.parent.name}/{directory.name}"]["start_controller"], "123")
            self.assertEqual(controller.create_expected.call_count, 3)

    def test_single_short_completion_keeps_its_identity_and_default_basis(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / "models.json"
            registry.write_text(json.dumps({"models": {}, "aliases": {}}))
            run_id = "retrain-20261002-basis-gaussian-default128"
            model = root / "runs/CrI3/runs-v3" / run_id / "outputs/completed/model"
            model.mkdir(parents=True)
            (model.parent / "deepx.log").write_text("Val-Loss 1.0\n[done] Training completed!\n")
            (model / "train.toml").write_text(
                '[model.advanced]\nbasis_type = "gaussian"\nbasis_num = 0\n'
                '[process.train.scheduler]\nwcd_decay_steps = 44000\n'
                '[data.dataloader]\nbatch_size = 1\n[system]\nrandom_seed = 42\n'
            )
            with patch.multiple(supplement, ROOT=root, REGISTRY=registry, CONTROL=root), \
                    patch.object(supplement, "checkpoint_info", return_value=(100, "digest")):
                supplement.register([("CrI3", run_id, "gaussian", 0)], "short")
            data = json.loads(registry.read_text())
            self.assertEqual(len(data["models"]), 1)
            record = next(iter(data["models"].values()))
            self.assertEqual(record["stage"], "short")
            self.assertEqual(record["absolute_basis_num"], 128)
            self.assertEqual(record["model_path"], str(model))
            self.assertNotIn("CrI3/capacity-scan-gaussian-default128", data["aliases"])

    def test_streaming_controller_resolves_tools_and_attaches_inference_dependency(self):
        import importlib
        from evaluation import submit_basis_size_smoothness as smoothness
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text("{}")
            control = smoothness.configured_controller(root, "CrI3", "long")
            scorer = importlib.import_module("score")
            importlib.import_module("infer")
            with patch.object(scorer, "load_streaming_state", return_value={"structures": ["s1"], "processed_structures": []}), \
                    patch.object(control, "complete_outputs", return_value=False), \
                    patch.object(control, "infer_submit", return_value="15400"), \
                    patch.object(control, "submit_controller") as submit:
                control.start(root, "CrI3", "run-long", True)
            submit.assert_called_once_with(root, "CrI3", "run-long", "stream-zero", "afterok:15400")


if __name__ == "__main__":
    unittest.main()
