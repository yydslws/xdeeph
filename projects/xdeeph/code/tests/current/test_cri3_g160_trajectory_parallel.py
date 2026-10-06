"""Check committed-checkpoint scheduling and single-writer trajectory aggregation."""

import csv
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[2] / "tools/cri3_g160_trajectory.py"
spec = importlib.util.spec_from_file_location("cri3_trajectory", MODULE)
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


class StopLoop(Exception):
    pass


class ParallelTrajectoryTest(unittest.TestCase):
    def test_requires_both_committed_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary)
            for kind in ("params", "states"):
                directory = model / kind / "latest.pytree/epoch_67"
                (directory / "default").mkdir(parents=True)
                (directory / "default/_METADATA").write_text("{}")
                (directory / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": None}))
            self.assertFalse(t.checkpoint_ready(model, "latest", 67))
            p = model / "params/latest.pytree/epoch_67/_CHECKPOINT_METADATA"
            p.write_text(json.dumps({"commit_timestamp_nsecs": 100}))
            self.assertFalse(t.checkpoint_ready(model, "latest", 67))
            p = model / "states/latest.pytree/epoch_67/_CHECKPOINT_METADATA"
            p.write_text(json.dumps({"commit_timestamp_nsecs": 101}))
            self.assertTrue(t.checkpoint_ready(model, "latest", 67))

    def test_submits_before_training_end_and_bounds_concurrency(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            execution = root / "execution"
            execution.mkdir()
            (execution / "deepx.log").write_text("\n".join(
                f"[train] Epoch {e} | Val-Loss 5e-5" for e in (67, 134, 201, 268)))
            submitted = []

            def command(args, **kwargs):
                if args[0] == "scontrol":
                    return subprocess.CompletedProcess(args, 0, stdout="JobState=RUNNING", stderr="")
                if "--parsable" in args:
                    submitted.append(args)
                return subprocess.CompletedProcess(args, 0, stdout=str(1000 + len(submitted)), stderr="")

            def attach(point):
                point["step"] = point["epoch"] * 588
                return point

            with patch.object(t, "OUT", root / "output"), patch.object(t, "EXECUTION", execution), \
                 patch.object(t, "check_protected"), patch.object(t, "checkpoint_ready", return_value=True), \
                 patch.object(t, "file_sha256", return_value="identical-split"), \
                 patch.object(t, "attach_step", side_effect=attach), \
                 patch.object(t.subprocess, "run", side_effect=command), \
                 patch.object(t.time, "sleep", side_effect=StopLoop):
                with self.assertRaises(StopLoop):
                    t.control_loop()
                jobs = json.loads((t.OUT / "parallel-jobs.json").read_text())
                self.assertEqual(set(jobs), {"67", "134"})
                self.assertEqual(len(submitted), 2)
                self.assertTrue(all("evaluate-point.sh" in args[-2] for args in submitted))
                self.assertTrue(all(not any("dependency" in value for value in args) for args in submitted))

    def test_merges_five_completed_workers_without_resubmission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            execution = root / "execution"
            execution.mkdir()
            (execution / "deepx.log").write_text("[test] Use-Best-Epoch 338")
            points = [{"epoch": e, "step": e * 588} for e in (67, 134, 201, 268, 338)]
            with patch.object(t, "OUT", root / "output"), patch.object(t, "EXECUTION", execution):
                jobs = {}
                for point in points:
                    directory = t.worker_root(point["epoch"])
                    directory.mkdir(parents=True)
                    (directory / "worker-status.json").write_text('{"status": "complete"}')
                    (directory / "checkpoint.json").write_text(json.dumps({"summary": point}))
                    keys = ("step", "epoch", "validation_mae", "R", "S", "DTR", "zero_repeat", "SNR")
                    with (directory / "trajectory-details.csv").open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=keys)
                        writer.writeheader()
                        writer.writerows([{**dict.fromkeys(keys, "1.0"), "step": point["step"],
                                           "epoch": point["epoch"]} for _ in range(8)])
                    jobs[str(point["epoch"])] = {"job_id": str(point["epoch"])}
                (t.OUT / "parallel-jobs.json").write_text(json.dumps(jobs))
                with patch.object(t, "check_protected"), patch.object(t, "checkpoint_inventory", return_value=points), \
                     patch.object(t, "summarize") as summarize, patch.object(t.subprocess, "run") as run:
                    t.control_loop()
                run.assert_not_called()
                summaries, details = summarize.call_args.args
                self.assertEqual(len(summaries), 5)
                self.assertEqual(len(details), 40)
                self.assertIsInstance(details[0]["step"], int)
                self.assertIsInstance(details[0]["R"], float)
                self.assertEqual(json.loads((t.OUT / "status.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
