import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("evaluate_all", Path(__file__).with_name("evaluate_all.py"))
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class AllTrainedEvaluationTests(unittest.TestCase):
    def test_checkpoint_requires_paired_non_temporary_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary)
            for name in ("params/best.pytree/epoch_4", "states/best.pytree/epoch_4",
                         "params/best.pytree/epoch_9", "states/best.pytree/epoch_10.orbax-checkpoint-tmp"):
                (model / name).mkdir(parents=True)
            (model / "params/best.pytree/epoch_4/weights").write_text("checkpoint")
            self.assertEqual(evaluation.checkpoint_epoch(model), 4)
            self.assertIsNotNone(evaluation.checkpoint_identity(model))

    def test_hardlinked_model_copy_has_same_checkpoint_identity(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a", Path(temporary) / "b"
            for model in (a, b):
                for name in ("params/best.pytree/epoch_4", "states/best.pytree/epoch_4"):
                    (model / name).mkdir(parents=True)
            source = a / "params/best.pytree/epoch_4/weights"
            source.write_text("checkpoint")
            os.link(source, b / "params/best.pytree/epoch_4/weights")
            self.assertEqual(evaluation.checkpoint_identity(a), evaluation.checkpoint_identity(b))

    def test_protocol_signature_ignores_paths_but_not_angles_or_records(self):
        manifest = {"metric_version": "se-taylor-v1", "structures": [{"structure_id": "1"}],
                    "profiles": {p: {"graph_path": "/old", "records": [{"sign": 1}], "state_count": 1}
                                 for p in ("zero", "perturbations")}}
        other = json.loads(json.dumps(manifest))
        other["profiles"]["zero"]["graph_path"] = "/new"
        self.assertEqual(evaluation.protocol_signature(manifest), evaluation.protocol_signature(other))
        other["tangent_angles_deg"] = [5, 10, 20]
        self.assertNotEqual(evaluation.protocol_signature(manifest), evaluation.protocol_signature(other))
        other.pop("tangent_angles_deg")
        other["profiles"]["perturbations"]["records"][0]["sign"] = -1
        self.assertNotEqual(evaluation.protocol_signature(manifest), evaluation.protocol_signature(other))

    def test_inventory_deduplicates_aliases_and_includes_historical_and_rerun(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for material in ("CrI3", "NiBr2"):
                (root / "results" / material / "evaluations-v3").mkdir(parents=True)
            bases = [root / "runs/CrI3/runs-v3", root / "runs/CrI3/runs",
                     root / "results/CrI3/evaluations-v3/basis-short-rerun-1/runs"]
            for i, base in enumerate(bases):
                model = base / f"run{i}/outputs/date/model"
                for part in ("params", "states"):
                    (model / part / "best.pytree/epoch_4").mkdir(parents=True)
                (model / "params/best.pytree/epoch_4/weights").write_text("checkpoint")
                (model / "train.toml").write_text('[model.advanced]\nbasis_type="gaussian"\nbasis_num=0\n')
                (model.parent / "deepx.log").write_text("Val-Loss 1.0\n[done] Training completed!")
            (bases[0] / "alias").symlink_to(bases[0] / "run0", target_is_directory=True)
            with patch.object(evaluation, "PROJECT", root):
                records, _ = evaluation.inventory()
            self.assertEqual(len(records), 3)
            self.assertEqual({r["source"] for r in records}, {"v3", "historical", "basis-short-rerun-1"})
            self.assertEqual({r["absolute_basis_num"] for r in records}, {128})
            self.assertEqual(sorted(len(r["aliases"]) for r in records), [1, 1, 2])

    def test_report_keeps_gate_failed_models_and_separates_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = {"material": "CrI3", "status": "needs_evaluation", "source": "v3", "stage": "short",
                    "budget": 44000, "basis_type": "gaussian", "absolute_basis_num": 128}
            records = [{**base, "model_id": "a", "validation_mae": 1.0},
                       {**base, "model_id": "b", "validation_mae": 1.3},
                       {**base, "model_id": "c", "stage": "long", "validation_mae": 2.0}]
            evaluation.write_json(root / "plan.json", {"records": records, "excluded": [], "historical_observations": []})
            with patch.object(evaluation, "CAMPAIGN", root):
                evaluation.report()
            rows = evaluation.read_json(root / "summary.json")["records"]
            self.assertEqual(len(rows), 3)
            self.assertTrue(rows[0]["accuracy_gate_pass"])
            self.assertFalse(rows[1]["accuracy_gate_pass"])
            self.assertTrue(rows[2]["accuracy_gate_pass"])
            self.assertEqual(rows[1]["accuracy_gate"], 1.2)


if __name__ == "__main__":
    unittest.main()
