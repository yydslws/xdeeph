
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from common.basis_semantics import effective_basis_num
from run_management.experiment_manager import (
    BASIS_SIZE_EXPERIMENT_TYPE,
    BASIS_SIZE_HYPOTHESIS,
    plan_basis_size_training,
    create_evaluation_experiment,
    create_experiment,
    ensure_basis_size_experiment,
    migrate_row,
    update_job_status,
    register_checkpoint,
    register_run,
    prepare_benchmark_plans,
    run_evaluation_benchmark,
    summary_rows,
    summarize_evaluation,
    update_gate,
    update_pareto,
    write_summary,
    write_json,
    _taylor_value,
    check_storage,
    basis_size_report_records,
    canonical_basis_size_keys,
    validate_canonical_basis_size_manifest,
    main,
)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "code" / "CrI3").mkdir(parents=True)
        (self.root / "code" / "NiBr2").mkdir(parents=True)
        (self.root / "runs" / "CrI3" / "runs-v3" / "g1").mkdir(parents=True)
        (self.root / "runs" / "CrI3" / "runs-v3" / "g2").mkdir(parents=True)
        header = "run_id,material,backbone_run,basis_type,basis_num,lr,batch_size,num_blocks,budget,seed,val_mae,best_step,stage,status\n"
        (self.root / "code" / "CrI3" / "runs-v3.csv").write_text(
            header
            + "g1,CrI3,wide,gaussian,0,0.001,1,3,44000,42,1.0,10,short,done\n"
            + "g2,CrI3,wide,gaussian,128,0.001,1,3,44000,42,1.2,10,short,done\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_gaussian_zero_is_effective_128(self):
        self.assertEqual(effective_basis_num("gaussian", 0), 128)
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "g1", "basis_type": "gaussian", "basis_num": "0"}, "test")
        self.assertEqual(record["basis"]["effective_basis_num"], 128)
        self.assertEqual(record["display_name"], "gaussian-basis128")

    def test_current_summary_rejects_historical_root_and_symlink_escape(self):
        old = self.root / "control/lifecycle/summary"
        with self.assertRaisesRegex(ValueError, "results/summaries"):
            write_summary(self.root, [], destination=old)
        self.assertFalse(old.exists())
        canonical = self.root / "results/summaries"
        canonical.mkdir(parents=True)
        outside = self.root / "old-summary"
        outside.mkdir()
        (canonical / "alias").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "results/summaries"):
            write_summary(self.root, [], destination=canonical / "alias")
        paths = write_summary(self.root, [], destination=canonical / "scoped/CrI3")
        self.assertTrue(all(p.is_relative_to(canonical) for p in paths))

    def test_gate_is_material_run_type_budget_scoped_and_inclusive(self):
        records = update_job_status(self.root)
        values = {r["run_id"]: r["validation"] for r in records}
        self.assertTrue(values["g1"]["accuracy_gate_pass"])
        self.assertTrue(values["g2"]["accuracy_gate_pass"])
        self.assertEqual(values["g1"]["gate_threshold"], 1.2)

    def test_register_requires_experiment_and_is_idempotent(self):
        create_experiment(self.root, "exp", material="CrI3", name="basis sweep", hypothesis="test", controlled=["budget"], changed="basis_num")
        first = register_run(self.root, material="CrI3", run_id="new", experiment_id="exp", run_type_value="short")
        second = register_run(self.root, material="CrI3", run_id="new", experiment_id="exp", run_type_value="short")
        self.assertEqual(first, second)

    def test_summary_projection_is_consistent(self):
        records = update_job_status(self.root)
        paths = write_summary(self.root, records)
        with paths[0].open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        payload = json.loads(paths[1].read_text(encoding="utf-8"))
        self.assertEqual(len(rows), len(payload["rows"]))
        self.assertIn("effective_basis_num", rows[0])
        self.assertEqual(len(summary_rows(records)), 2)

    def test_benchmark_plan_is_idempotent_and_pinned(self):
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "eligible", "basis_type": "gaussian", "basis_num": "0", "status": "done", "val_mae": "1.0"}, "test")
        record["training"]["status"] = "completed"
        record["training"]["checkpoint_path"] = str(self.root / "checkpoint")
        (self.root / "checkpoint" / "run" / "model" / "params" / "best.pytree" / "epoch_1").mkdir(parents=True)
        record["validation"]["accuracy_gate_pass"] = True
        first = prepare_benchmark_plans(self.root, [record])
        second = prepare_benchmark_plans(self.root, [record])
        self.assertEqual(len(first), len(second), 1)
        script = next((self.root / "control" / "benchmarks").rglob("prepare_inputs.sh")).read_text()
        self.assertIn("#SBATCH --partition=gpu", script)
        self.assertIn("#SBATCH --nodelist=qdd10nb24a10g1", script)
        self.assertIn("#SBATCH --gres=gpu:1", script)

    def test_benchmark_plan_keeps_gate_failed_completed_checkpoint(self):
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "gate-failed", "basis_type": "bessel", "basis_num": 12, "status": "done", "val_mae": "2.0"}, "test")
        record["training"]["status"] = "completed"
        record["training"]["checkpoint_path"] = str(self.root / "checkpoint-gate-failed")
        checkpoint = self.root / "checkpoint-gate-failed" / "params" / "best.pytree" / "epoch_1"
        checkpoint.mkdir(parents=True)
        record["validation"]["accuracy_gate_pass"] = False
        plans = prepare_benchmark_plans(self.root, [record])
        self.assertEqual(len(plans), 1)

    def test_evaluation_lifecycle_register_plan_and_summary(self):
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "eval-run", "basis_type": "gaussian", "basis_num": "0", "status": "done", "val_mae": "1.0"}, "test")
        record["training"]["status"] = "completed"
        record["validation"].update({"mae": 1.0, "accuracy_gate_pass": True})
        record["training"]["checkpoint_path"] = str(self.root / "checkpoint")
        (self.root / "checkpoint" / "model" / "params" / "best.pytree" / "epoch_1").mkdir(parents=True)
        write_json(self.root / "control" / "runs" / "CrI3" / "eval-run.json", record)
        create_evaluation_experiment(self.root, "directional", material="CrI3", name="directional", hypothesis="fixed magnitude")
        register_checkpoint(self.root, evaluation_id="directional", material="CrI3", run_id="eval-run")
        result = run_evaluation_benchmark(self.root, "directional")
        self.assertEqual(result["plans"], 1)
        paths = summarize_evaluation(self.root, "directional")
        self.assertTrue(all(path.exists() for path in paths))
        self.assertIn("evaluation_id", paths[0].read_text(encoding="utf-8").splitlines()[0])

    def test_capacity_experiment_contract_and_summary_fields(self):
        experiment = ensure_basis_size_experiment(self.root, "CrI3", stage="mixed")
        self.assertEqual(experiment["experiment_type"], BASIS_SIZE_EXPERIMENT_TYPE)
        self.assertEqual(experiment["hypothesis"], BASIS_SIZE_HYPOTHESIS)
        self.assertEqual(experiment["changed_variables"], ["basis_type", "basis_num"])
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "capacity-scan-gaussian-default128", "basis_type": "gaussian", "basis_num": "0", "status": "done", "val_mae": "1.0"}, "test")
        record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
        record["evaluation"]["formal_metric"].update({"directional_taylor_residual": 0.1, "directional_taylor_residual_mean": 0.1, "directional_taylor_residual_median": 0.1, "directional_taylor_residual_p90": 0.2, "directional_taylor_residual_worst": 0.3, "directional_taylor_residual_worst_structure": "s1"})
        update_gate([record])
        update_pareto([record])
        row = summary_rows([record])[0]
        self.assertEqual(row["absolute_basis_num"], 128)
        self.assertEqual(row["basis_num_status"], "resolved")
        self.assertIn("directional_taylor_residual_p90", row)
        self.assertIn("pareto_status", row)

    def test_capacity_manifest_rejects_legacy_alias_and_dry_run(self):
        manifest = self.root / "experiments" / "basis-size-comparison-20260929" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"candidates": [{"material": "CrI3", "family": "gaussian", "label": "c2", "basis_num": 192, "run_id": "capacity-scan-gaussian-c2"}]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            plan_basis_size_training(self.root, "CrI3", "short", dry_run=True)
        manifest.write_text(json.dumps({"candidates": [{"material": "CrI3", "family": "gaussian", "label": "default128", "basis_num": None, "run_id": "capacity-scan-gaussian-default128"}]}), encoding="utf-8")
        plan = plan_basis_size_training(self.root, "CrI3", "short", dry_run=True)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["candidates"][0]["absolute_basis_num"], 128)
        self.assertTrue(Path(plan["plan_path"]).is_file())

    def test_canonical_basis_manifest_is_exact_12_candidate_grid(self):
        manifest = json.loads((Path("/share/lws/projects/xdeeph") / "experiments/basis-size-comparison-20260929/manifest.json").read_text(encoding="utf-8"))
        validate_canonical_basis_size_manifest(manifest)
        self.assertEqual(len(canonical_basis_size_keys()), 24)
        with self.assertRaises(ValueError):
            validate_canonical_basis_size_manifest({"candidates": manifest["candidates"][:-1]})

    def test_long_plan_includes_completed_gate_failed_candidate(self):
        manifest_path = self.root / "experiments/basis-size-comparison-20260929/manifest.json"
        manifest_path.parent.mkdir(parents=True)
        candidates = []
        for family, label, basis_num in (("gaussian", "n96", 96), ("gaussian", "default128", None), ("gaussian", "n160", 160), ("bessel", "n12", 12), ("bessel", "n16", 16), ("bessel", "n20", 20)):
            candidates.append({"material": "CrI3", "family": family, "label": label, "basis_num": basis_num, "run_id": f"capacity-scan-{family}-{label}"})
        manifest_path.write_text(json.dumps({"candidates": candidates}), encoding="utf-8")
        for candidate in candidates:
            run_id = candidate["run_id"]
            record = migrate_row(self.root, {"material": "CrI3", "run_id": run_id, "basis_type": candidate["family"], "basis_num": candidate["basis_num"] or 0, "status": "done", "val_mae": 10.0}, "test")
            record["run_type"] = "short"
            record["training"]["status"] = "completed"
            write_json(self.root / "control" / "runs" / "CrI3" / f"{run_id}.json", record)
        plan = plan_basis_size_training(self.root, "CrI3", "long", dry_run=True)
        self.assertEqual(plan["selected_count"], 6)

    def test_pareto_gate_is_stage_and_budget_scoped(self):
        first = migrate_row(self.root, {"material": "CrI3", "run_id": "capacity-scan-gaussian-n96", "basis_type": "gaussian", "basis_num": "96", "status": "done", "val_mae": "1.0", "budget": "44000", "stage": "short"}, "test")
        second = migrate_row(self.root, {"material": "CrI3", "run_id": "capacity-scan-bessel-n12", "basis_type": "bessel", "basis_num": "12", "status": "done", "val_mae": "1.1", "budget": "44000", "stage": "short"}, "test")
        for record, value in ((first, 0.5), (second, 0.2)):
            record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
            record["training"]["status"] = "completed"
            record["evaluation"]["formal_metric"]["directional_taylor_residual"] = value
        update_gate([first, second])
        update_pareto([first, second])
        self.assertEqual(first["pareto_status"], "pareto")
        self.assertEqual(second["pareto_status"], "pareto")
        self.assertEqual(first["validation"]["gate_threshold"], 1.2)

    def test_unknown_legacy_basis_is_visible_but_not_pareto(self):
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "basis-gaussian-c2", "status": "done", "val_mae": "1.0"}, "legacy")
        record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
        update_gate([record])
        update_pareto([record])
        self.assertEqual(record["basis"]["basis_num_status"], "unknown")
        self.assertEqual(record["pareto_status"], "legacy_unknown")
        record["experiment_type"] = "generic"
        selected = basis_size_report_records([record])
        self.assertEqual(selected[0]["pareto_status"], "legacy_unknown")
        self.assertFalse(selected[0]["current_capacity_candidate"])

    def test_create_is_idempotent_and_reconcile_preserves_manual_evaluation(self):
        kwargs = dict(material="CrI3", name="manual", hypothesis="test", controlled=["budget"], changed="basis_num")
        self.assertEqual(create_experiment(self.root, "manual", **kwargs), create_experiment(self.root, "manual", **kwargs))
        record = register_run(self.root, material="CrI3", run_id="manual-run", experiment_id="manual")
        record["directional_benchmark"].update({"evaluation_id": "existing", "status": "reported"})
        write_json(self.root / "control/runs/CrI3/manual-run.json", record)
        records = update_job_status(self.root)
        actual = next(r for r in records if r["run_id"] == "manual-run")
        self.assertEqual(actual["directional_benchmark"]["evaluation_id"], "existing")
        self.assertEqual(actual["experiment_id"], "manual")

    def test_mean_is_formal_and_diagnostic_cannot_drive_pareto(self):
        record = migrate_row(self.root, {"material": "CrI3", "run_id": "capacity-scan-gaussian-n96", "basis_type": "gaussian", "basis_num": 96, "status": "done", "val_mae": 1}, "test")
        record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
        record["evaluation"]["formal_metric"].update({"directional_taylor_residual_mean": 0.3, "directional_taylor_residual_median": 0.1})
        self.assertEqual(_taylor_value(record), 0.3)
        record["evaluation"]["formal_metric"] = {}
        record["directional_benchmark"]["smoothness_summary"] = {"directional_taylor_residual": 0.01}
        update_gate([record])
        update_pareto([record])
        self.assertEqual(record["pareto_status"], "metric_unavailable")

    def test_short_long_and_history_do_not_share_gate(self):
        records = []
        for run_id, stage, value in (("capacity-scan-gaussian-n96", "short", 1), ("capacity-scan-bessel-n12", "short", 1.21), ("capacity-scan-gaussian-n96-long", "long", 0.1), ("basis-gaussian-c2", "short", 0.01)):
            record = migrate_row(self.root, {"material": "CrI3", "run_id": run_id, "stage": stage, "basis_type": "gaussian", "basis_num": 96, "status": "done", "val_mae": value, "budget": 44000}, "test")
            record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
            record["current_capacity_candidate"] = not run_id.startswith("basis-")
            record["evaluation"]["formal_metric"]["directional_taylor_residual"] = 0.1
            records.append(record)
        update_gate(records)
        update_pareto(records)
        self.assertEqual(records[0]["validation"]["gate_threshold"], 1.2)
        self.assertIn(records[1]["pareto_status"], {"pareto", "dominated"})
        self.assertEqual(records[2]["validation"]["gate_threshold"], 0.12)
        self.assertEqual(records[3]["pareto_status"], "metric_unavailable")

    def test_filtered_summary_preserves_global_summary(self):
        records = update_job_status(self.root)
        original = write_summary(self.root, records)[0].read_text()
        main(["--root", str(self.root), "summary", "--material", "CrI3"])
        self.assertEqual((self.root / "results/summaries/runs.csv").read_text(), original)

    def test_storage_failure_is_recorded(self):
        from collections import namedtuple
        usage = namedtuple("Usage", "total used free")
        with patch("run_management.experiment_manager.shutil.disk_usage", return_value=usage(100, 100, 0)):
            result = check_storage(self.root)
        self.assertFalse(result["submit_allowed"])
        self.assertEqual(result["status"], "preflight_failed")

    def test_root_partition_full_does_not_block_shared_project(self):
        from collections import namedtuple
        usage = namedtuple("Usage", "total used free")

        def filesystem_usage(path):
            if path == Path("/"):
                return usage(10 << 30, 10 << 30, 0)
            return usage(10 << 30, 0, 10 << 30)

        with patch("run_management.experiment_manager.shutil.disk_usage", side_effect=filesystem_usage) as disk_usage:
            result = check_storage(self.root)
        self.assertTrue(result["submit_allowed"])
        self.assertNotIn(Path("/"), [call.args[0] for call in disk_usage.call_args_list])
        self.assertIn(str(self.root / "tmp"), result["checks"])

    def test_material_reconcile_preserves_other_membership(self):
        create_experiment(self.root, "ni", material="NiBr2", name="Ni", hypothesis="test", controlled=[], changed="basis_num")
        register_run(self.root, material="NiBr2", run_id="kept", experiment_id="ni")
        update_job_status(self.root, "CrI3")
        science = self.root / "experiments/ni/experiment.json"
        before = science.read_bytes()
        experiment = json.loads((self.root / "control/status-sync/experiments/ni/state.json").read_text())
        self.assertEqual(experiment["included_runs"], ["kept"])
        update_job_status(self.root, "CrI3")
        self.assertEqual(science.read_bytes(), before)

    def test_pareto_uses_mean_and_ignores_response_strength(self):
        records = []
        for run_id, mae, mean, median, amplitude in (("capacity-scan-gaussian-n96", 1, 0.1, 0.5, 999), ("capacity-scan-bessel-n12", 1.1, 0.2, 0.01, 0.01)):
            record = migrate_row(self.root, {"material": "CrI3", "run_id": run_id, "basis_type": "gaussian", "basis_num": 96, "val_mae": mae, "status": "done"}, "test")
            record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
            record["evaluation"]["formal_metric"].update({"directional_taylor_residual_mean": mean, "directional_taylor_residual_median": median})
            record["directional_benchmark"]["response_summary"] = {"full": {"mean": amplitude}}
            records.append(record)
        update_gate(records)
        update_pareto(records)
        self.assertEqual([r["pareto_status"] for r in records], ["pareto", "dominated"])


if __name__ == "__main__":
    unittest.main()
