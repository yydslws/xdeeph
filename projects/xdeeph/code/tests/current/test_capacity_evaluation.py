
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluation.submit_capacity_smoothness as evaluation
import lifecycle.experiment_lifecycle as lifecycle


class CapacityEvaluationTests(unittest.TestCase):
    def test_runtime_failure_clears_only_after_valid_formal_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lifecycle.write_json(lifecycle.capacity_manifest_path(root), {})
            run_id = "capacity-scan-bessel-n20"
            record = {
                "material": "CrI3",
                "run_id": run_id,
                "run_type": "short",
                "experiment_type": lifecycle.CAPACITY_EXPERIMENT_TYPE,
                "evaluation": {"capacity_failure": {"job_id": "failed"}},
            }
            with patch.object(
                lifecycle, "load_capacity_candidates", return_value=[{"run_id": run_id}]
            ):
                with patch("evaluation.capacity_metrics.formal_summary", return_value={}):
                    lifecycle.attach_capacity_formal_results(root, [record])
                self.assertIn("capacity_failure", record["evaluation"])
                with patch(
                    "evaluation.capacity_metrics.formal_summary", return_value={"mean": 0.01}
                ):
                    lifecycle.attach_capacity_formal_results(root, [record])
                self.assertNotIn("capacity_failure", record["evaluation"])
                self.assertEqual(record["evaluation"]["status"], "completed")

    def test_fresh_cache_preserves_model_data_and_original_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "graph").mkdir(parents=True)
            graph = source / "graph" / "example.npz"
            graph.touch()
            old_cache = source / ".jax_jit_cache"
            old_cache.mkdir()
            text = f'[system]\nfloat_type = "fp32"\n[data]\ninputs_dir = "{source}"\noutputs_dir = "{root}/outputs"\n[model]\nmodel_dir = "{root}/checkpoint"\n'
            original = tomllib.loads(text)
            manifest = {"profiles": {"zero": {"graph_path": str(graph)}}}
            result = evaluation.isolated_cache_config(
                text, root / "job", manifest, "zero", 1
            )
            inputs = Path(result["data"]["inputs_dir"])
            self.assertEqual((inputs / "graph/example.npz").resolve(), graph.resolve())
            self.assertFalse((inputs / ".jax_jit_cache").exists())
            self.assertTrue(old_cache.is_dir())
            self.assertEqual(result["model"], original["model"])
            self.assertEqual(result["system"], original["system"])
            self.assertEqual(
                result["data"]["outputs_dir"], original["data"]["outputs_dir"]
            )
            self.assertEqual(
                evaluation.isolated_cache_config(
                    text, root / "job", manifest, "zero", 1
                ),
                result,
            )
            retry = evaluation.isolated_cache_config(
                text, root / "job", manifest, "zero", 2
            )
            self.assertNotEqual(
                result["data"]["inputs_dir"], retry["data"]["inputs_dir"]
            )

    def test_fresh_cache_requires_a_selected_submit_run(self):
        with patch(
            "sys.argv",
            [
                "submit_capacity_smoothness.py",
                "submit",
                "--material",
                "CrI3",
                "--fresh-jit-cache",
            ],
        ):
            with self.assertRaises(SystemExit) as error:
                evaluation.main()
            self.assertEqual(error.exception.code, 2)

    def test_long_inputs_reuse_short_protocol_and_survive_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            short_root = Path(directory) / "short"
            long_root = Path(directory) / "long"
            for profile in ("zero", "perturbations"):
                (short_root / "inputs" / profile / "graph").mkdir(parents=True)
            long_root.mkdir()
            cache = long_root / "inputs" / "zero" / ".jax_jit_cache"
            cache.mkdir(parents=True)
            evaluation.ensure_long_inputs(long_root, short_root)
            evaluation.ensure_long_inputs(long_root, short_root)
            self.assertEqual(
                (long_root / "inputs/zero/graph").resolve(),
                (short_root / "inputs/zero/graph").resolve(),
            )
            self.assertTrue(cache.is_dir())

    def test_long_inputs_fail_before_submit_when_protocol_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                evaluation.ensure_long_inputs(
                    Path(directory), Path(directory) / "missing"
                )

    def test_controller_script_uses_canonical_runtime_and_slurm_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            script = evaluation.controller_script(
                Path(directory),
                "NiBr2",
                "capacity-scan-gaussian-default128-long",
                "long",
                "start",
            )
            text = script.read_text()
            for required in (
                "--partition=gpu",
                "--gres=gpu:1",
                "--nodelist=qdd10nb24a10g1",
                "--output=/share/lws/slurm/%x-%j.out",
                "--error=/share/lws/slurm/%x-%j.err",
                "/share/lws/environments/deeph/bin/python",
                "export TMPDIR=/share/lws/projects/xdeeph/tmp",
                'export TMP="$TMPDIR" TEMP="$TMPDIR"',
                'MPLCONFIGDIR="$TMPDIR/matplotlib"',
                'PYTHONPYCACHEPREFIX="$TMPDIR/pycache"',
            ):
                self.assertIn(required, text)
            name = next(
                line.split("=", 1)[1]
                for line in text.splitlines()
                if "--job-name=" in line
            )
            self.assertLessEqual(len(name), 40)

    def test_storage_blocks_sbatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = evaluation.controller_script(
                root, "CrI3", "capacity-scan-gaussian-n96", "short", "start"
            )
            with (
                patch.object(evaluation, "active_job", return_value=None),
                patch.object(
                    evaluation,
                    "capacity_storage_preflight",
                    return_value={"submit_allowed": False},
                ),
                patch.object(evaluation.subprocess, "run") as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "storage preflight"):
                    evaluation.checked_submit(root, script)
                run.assert_not_called()

    def test_active_job_is_reused_without_submit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(evaluation, "active_job", return_value="123"),
                patch.object(evaluation.subprocess, "run") as run,
            ):
                self.assertEqual(
                    evaluation.checked_submit(root, root / "submit.sh"), "123"
                )
                run.assert_not_called()

    def test_test_only_precedes_submit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = evaluation.controller_script(
                root, "CrI3", "capacity-scan-bessel-n12", "short", "score"
            )
            with (
                patch.object(evaluation, "active_job", return_value=None),
                patch.object(evaluation, "storage_guard"),
                patch.object(
                    evaluation.subprocess,
                    "run",
                    side_effect=[
                        SimpleNamespace(stdout=""),
                        SimpleNamespace(stdout="123"),
                    ],
                ) as run,
            ):
                self.assertEqual(evaluation.checked_submit(root, script), "123")
                self.assertIn("--test-only", run.call_args_list[0].args[0])
                self.assertIn("--parsable", run.call_args_list[1].args[0])


if __name__ == "__main__":
    unittest.main()
