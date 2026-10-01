
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import copy
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from unittest.mock import patch

import evaluation.v3_gated_evaluation as campaign


def record(name="a", mae=1.0, source="v3", material="CrI3", stage="short", budget=44000):
    return {"model_id": name, "source": source, "validation_mae": mae,
            "material": material, "stage": stage, "budget": budget}


class SelectionTests(unittest.TestCase):
    def test_inclusive_boundary_and_historical_exclusion(self):
        selected, excluded, gates = campaign.select_records([
            record(), record("boundary", 1.2), record("outside", 1.20001),
            record("old", 0.01, source="historical")])
        self.assertEqual({r["model_id"] for r in selected}, {"a", "boundary"})
        self.assertEqual([r["model_id"] for r in excluded], ["outside"])
        self.assertEqual(gates[0]["threshold"], 1.2)

    def test_rerun_merges_with_v3_and_material_budget_stage_are_separate(self):
        selected, excluded, gates = campaign.select_records([
            record("rerun", 0.5, source="basis-short-rerun-20260927"), record("v3", 1.0),
            record("long", 1.0, stage="long", budget=202000),
            record("other-material", 1.0, material="NiBr2"),
            record("other-budget", 1.0, budget=88000)])
        self.assertEqual(len(gates), 4)
        self.assertEqual([r["model_id"] for r in excluded], ["v3"])
        self.assertEqual(len(selected), 4)

    def test_missing_and_nonfinite_mae_never_set_gate(self):
        selected, excluded, _ = campaign.select_records([
            record(), record("none", None), record("nan", float("nan")), record("inf", float("inf"))])
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(excluded), 3)


class IntegrityTests(unittest.TestCase):
    def test_deleted_log_uses_only_exact_predeletion_frozen_mae_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = {**record(), "index": 0, "checkpoint_sha256": "checkpoint", "checkpoint_epoch": 3,
                        "test_mae": 0.9, "mae_source": "deleted-log", "mae_source_sha256": "original-log-hash"}
            frozen = {"plan_sha256": "frozen", "records": [original]}
            path = Path(temporary) / "evidence.json"
            payload = campaign.frozen_mae_evidence(original, frozen)
            campaign.write_json(path, payload)
            runtime = {**original, "mae_evidence_path": str(path), "mae_evidence_sha256": campaign.file_digest(path)}
            campaign.verify_mae(runtime, frozen)
            payload["test_mae"] = 0.0
            campaign.write_json(path, payload)
            runtime["mae_evidence_sha256"] = campaign.file_digest(path)
            with self.assertRaises(RuntimeError):
                campaign.verify_mae(runtime, frozen)

    def test_preserved_checkpoint_survives_original_file_deletion(self):
        from evaluation.recover_v3_evaluation import hardlink
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "original"
            target = Path(temporary) / "registry" / "preserved"
            source.write_bytes(b"checkpoint payload")
            hardlink(source, target)
            self.assertEqual(source.stat().st_ino, target.stat().st_ino)
            source.unlink()
            self.assertEqual(target.read_bytes(), b"checkpoint payload")

    def test_recovery_certificate_requires_frozen_plan_and_exact_current_inputs(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            row = {**record(), "input_signatures": {"formal": "original"}}
            root = campaign.model_root(row) / "formal"
            campaign.write_json(root / "manifest.json", {})
            campaign.write_json(root / "input-recovery.json", {"plan_sha256": "frozen", "frozen_input_signature": "original",
                                "restored_input_signature": "restored", "verification": "all_structural_fields_and_magnetic_states_exact"})
            with patch.object(campaign, "input_signature", return_value="restored"):
                campaign.verify_inputs(row, "formal", {"plan_sha256": "frozen"})
                with self.assertRaises(RuntimeError):
                    campaign.verify_inputs(row, "formal", {"plan_sha256": "different"})
            with patch.object(campaign, "input_signature", return_value="tampered"):
                with self.assertRaises(RuntimeError):
                    campaign.verify_inputs(row, "formal", {"plan_sha256": "frozen"})

    def test_roundtrip_magnetic_state_recovery_requires_original_hash(self):
        import numpy as np
        from evaluation.recover_v3_evaluation import original_moment
        inputs = campaign.load_module("test_recovery_inputs", campaign.TOOLS / "inputs.py")
        original = np.asarray([[1.0, 3.35, 88.35, 245.14]], dtype=np.float32)
        transformed = original.copy()
        transformed[0, 2] = np.nextafter(transformed[0, 2], np.float32(-np.inf))
        transformed[0, 3] -= 360
        recovered = original_moment(transformed, 0, inputs.digest(original), inputs)
        np.testing.assert_array_equal(recovered, original)
        with self.assertRaises(RuntimeError):
            original_moment(transformed, 0, "not-the-frozen-hash", inputs)

    def test_array_runs_immediately_without_pilot_completion(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            frozen = {"concurrency": 8, "records": [], "pilots": [26, 39]}
            with patch.object(campaign, "plan", return_value=frozen), patch.object(campaign, "queue", return_value=[["123_0", campaign.JOB_NAME]]), patch.object(campaign, "check_pilots") as check:
                script = campaign.script_text([0, 1])
                self.assertIn("#SBATCH --array=0,1%8", script)
                self.assertNotIn("check-pilots", script)
                self.assertNotIn("--require-pilots", script)
                campaign._submit(False)
                check.assert_not_called()

    def test_concurrency_changes_scheduling_without_changing_frozen_plan(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            frozen = {"concurrency": 1, "records": [], "pilots": []}
            frozen["plan_sha256"] = campaign.object_digest(frozen)
            path = Path(temporary) / "plan.json"
            campaign.write_json(path, frozen)
            before = path.read_bytes()
            with patch.object(campaign, "queue", return_value=[]):
                campaign.set_concurrency(8)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(campaign.execution_concurrency(), 8)
            script = campaign.script_text([2, 3])
            self.assertIn("#SBATCH --array=2,3%8", script)
            self.assertIn("#SBATCH --gres=gpu:1", script)
            self.assertIn("#SBATCH --nodelist=qdd10nb24a10g1", script)
            self.assertNotIn("#SBATCH --array=", campaign.script_text([2, 3], pilot=True))
            for invalid in (0, 9, 1.5, True):
                with self.assertRaises(ValueError):
                    campaign.set_concurrency(invalid)

    def test_existing_array_throttle_is_updated_once_without_resubmission(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            with patch.object(campaign, "plan", return_value={"plan_sha256": "frozen"}), patch.object(campaign, "queue", return_value=[
                ["123_[2-7%1]", campaign.JOB_NAME], ["123_1", campaign.JOB_NAME],
                ["122", campaign.JOB_NAME + "-pilot"]]), patch.object(campaign.subprocess, "run") as run:
                campaign.set_concurrency(8)
            run.assert_called_once_with(["scontrol", "update", "JobId=123", "ArrayTaskThrottle=8"], check=True)

    def test_report_and_submit_serialize_concurrent_calls(self):
        for operation in ("report", "submit"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as temporary:
                entered, release, attempted = threading.Event(), threading.Event(), threading.Event()
                calls = []

                def action(*args):
                    calls.append(args)
                    if len(calls) == 1:
                        entered.set()
                        if not release.wait(5):
                            raise RuntimeError("Test did not release the first operation")

                def second():
                    attempted.set()
                    return getattr(campaign, operation)()

                with patch.object(campaign, "CAMPAIGN", Path(temporary)), patch.object(campaign, "_" + operation, side_effect=action):
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        first = executor.submit(getattr(campaign, operation))
                        try:
                            self.assertTrue(entered.wait(5))
                            other = executor.submit(second)
                            self.assertTrue(attempted.wait(5))
                            with self.assertRaises(TimeoutError):
                                other.result(timeout=0.1)
                            self.assertEqual(len(calls), 1)
                        finally:
                            release.set()
                        first.result(timeout=5)
                        other.result(timeout=5)
                self.assertEqual(len(calls), 2)

    def test_inventory_deduplicates_hardlinked_checkpoint_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            models = [project / "runs/CrI3/runs-v3" / name / "outputs/stamp/model" for name in ("a", "alias")]
            config = '[model.advanced]\nbasis_type="gaussian"\nbasis_num=0\n[process.train.scheduler]\nwcd_decay_steps=44000\n'
            for model in models:
                model.mkdir(parents=True)
                (model / "train.toml").write_text(config)
                (model.parent / "deepx.log").write_text("Val-Loss 1.0\n[test] Use-Best-Epoch 3 | Test-Loss 0.9")
                for kind in ("params", "states"):
                    (model / kind / "best.pytree/epoch_3/default").mkdir(parents=True)
            for kind in ("params", "states"):
                relative = Path(kind) / "best.pytree/epoch_3/default/weights"
                (models[0] / relative).write_bytes(b"checkpoint")
                os.link(models[0] / relative, models[1] / relative)
            base = campaign.upstream()
            base.PROJECT = project
            rows, _ = base.inventory()
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["aliases"]), 2)

    def test_paired_checkpoint_required_and_content_change_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary)
            for name in ("train.toml", "variables.json"):
                (model / name).write_text("source")
            params = model / "params/best.pytree/epoch_3/default"
            params.mkdir(parents=True)
            (params / "weights").write_bytes(b"weights")
            with self.assertRaises(ValueError):
                campaign.checkpoint_digest(model, 3)
            states = model / "states/best.pytree/epoch_3/default"
            states.mkdir(parents=True)
            (states / "weights").write_bytes(b"optimizer")
            before = campaign.checkpoint_digest(model, 3)
            (params / "weights").write_bytes(b"changed")
            self.assertNotEqual(before, campaign.checkpoint_digest(model, 3))

    def test_protocol_and_input_changes_invalidate_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            graph = Path(temporary) / "graph.npz"
            graph.write_bytes(b"graph")
            manifest = {"protocol_id": "v1", "profiles": {"p": {"graph_path": str(graph), "input_dir": "a", "records": [{"state_id": "s"}]}}}
            before = campaign.input_signature(manifest)
            relocated = copy.deepcopy(manifest)
            relocated["profiles"]["p"]["input_dir"] = "b"
            self.assertEqual(before, campaign.input_signature(relocated))
            relocated["protocol_id"] = "v2"
            self.assertNotEqual(before, campaign.input_signature(relocated))
            graph.write_bytes(b"changed")
            self.assertNotEqual(before, campaign.input_signature(manifest))

    def test_incomplete_outputs_do_not_skip_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({"profiles": {"p": {"records": [{"state_id": "a"}, {"state_id": "b"}]}}}))
            folder = root / "jobs/model/p/outputs/a"
            folder.mkdir(parents=True)
            (folder / "hamiltonian_pred.h5").write_bytes(b"prediction")
            self.assertFalse(campaign.outputs_complete(root, "model", "p"))
            folder = root / "jobs/model/p/outputs/b"
            folder.mkdir()
            (folder / "hamiltonian_pred.h5").write_bytes(b"prediction")
            self.assertTrue(campaign.outputs_complete(root, "model", "p"))

    def test_failed_stage_preserves_completed_stages_for_resume(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            row = record()
            campaign.stage_status(row, "formal_zero", "complete")
            campaign.stage_status(row, "formal_perturbations", "failed", error="inference failure")
            status = campaign.read_json(campaign.model_root(row) / "status.json")
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["stages"]["formal_zero"]["status"], "complete")
            campaign.stage_status(row, "formal_perturbations", "complete")
            status = campaign.read_json(campaign.model_root(row) / "status.json")
            self.assertEqual(status["stages"]["formal_perturbations"]["status"], "complete")

    def test_rollout_requires_both_completed_pilots(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            rows = [record("cri"), record("ni", material="NiBr2")]
            frozen = {"pilots": [0, 1], "records": rows, "plan_sha256": "frozen"}
            for row in rows:
                campaign.write_json(campaign.model_root(row) / "status.json", {"status": "completed", "plan_sha256": "frozen"})
            with patch.object(campaign, "plan", return_value=frozen):
                campaign.check_pilots()
                campaign.write_json(campaign.model_root(rows[1]) / "status.json", {"status": "failed"})
                with self.assertRaises(RuntimeError):
                    campaign.check_pilots()

    def test_frozen_plan_tampering_detected(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(campaign, "CAMPAIGN", Path(temporary)):
            value = {"records": [], "pilots": []}
            value["plan_sha256"] = campaign.object_digest(value)
            campaign.write_json(Path(temporary) / "plan.json", value)
            campaign.plan()
            value["records"] = [record()]
            campaign.write_json(Path(temporary) / "plan.json", value)
            with self.assertRaises(RuntimeError):
                campaign.plan()

    def test_complete_directional_coverage_and_finite_values_required(self):
        structures = [{"structure_id": "s"}]
        rows = [{"structure_id": "s", "path_id": f"az{az}", "partition": partition,
                 "scale_deg": scale, "taylor_residual": 0.1, "derivative_consistency": 0.2,
                 "interpolation_error": 0.3}
                for az in (0, 45, 90, 135) for partition in ("full_canonical", "onsite", "hopping")
                for scale in (5.0, 10.0)]
        curves = [{"curve": {"angles_deg": list(range(0, 361, 5)), "amplitude": [0.1] * 73}}] * 3
        payload = {"metrics": rows, "curves": curves}
        campaign.validate_directional(payload, structures)
        with self.assertRaises(RuntimeError):
            campaign.validate_directional({"metrics": rows[:-1], "curves": curves}, structures)
        rows[0]["interpolation_error"] = float("nan")
        with self.assertRaises(RuntimeError):
            campaign.validate_directional(payload, structures)


if __name__ == "__main__":
    unittest.main()
