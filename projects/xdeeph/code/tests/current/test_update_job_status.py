import csv
import datetime as dt
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from run_management.update_job_status import (
    build_rows,
    discover_submissions,
    parse_queue_output,
    render_markdown,
    update_snapshot,
)


class JobStatusSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Keep fixture records inside the production recent-record window.
        submitted_at = dt.datetime.now(dt.timezone.utc).isoformat()
        training = self.root / "control/training/exp/run"
        training.mkdir(parents=True)
        (training / "submission.json").write_text(json.dumps({
            "job_id": "15231", "submitted_at": submitted_at
        }), encoding="utf-8")
        evaluation = self.root / "control/evaluations/eval"
        evaluation.mkdir(parents=True)
        (evaluation / "submission.json").write_text(json.dumps({
            "job_id": "15228", "indices": [11, 12],
            "submitted_at": submitted_at
        }), encoding="utf-8")
        (self.root / "experiments/eval").mkdir(parents=True)
        (self.root / "experiments/eval/tasks.json").write_text(json.dumps([
            {"index": 11, "material": "CrI3", "run_id": "basis-gaussian-n288", "basis_type": "gaussian", "basis_num": 288},
            {"index": 12, "material": "NiBr2", "run_id": "basis-bessel-n32", "basis_type": "bessel", "basis_num": 32},
        ]), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_discovery_uses_submission_records_and_expands_arrays(self):
        rows = discover_submissions(self.root)
        self.assertEqual({row["job_id"] for row in rows}, {"15231", "15228_11", "15228_12"})
        array = next(row for row in rows if row["job_id"] == "15228_12")
        self.assertEqual(array["array_job_id"], "15228")
        self.assertEqual(array["material"], "NiBr2")
        self.assertEqual(array["array_index"], "12")

    def test_discovery_accepts_slurm_array_spec_in_job_id(self):
        path = self.root / "control/evaluations/spec"
        path.mkdir(parents=True)
        (path / "submission.json").write_text(json.dumps({"job_id": "17000[3-4]%2"}), encoding="utf-8")
        rows = discover_submissions(self.root)
        self.assertEqual({row["job_id"] for row in rows}, {"15231", "15228_11", "15228_12", "17000_3", "17000_4"})

    def test_discovery_never_traverses_excluded_mirror_or_history(self):
        for name in ("github-sync", "restructure", "cleanup", "jobs", "submission-history"):
            folder = self.root / "control" / name / "nested"
            folder.mkdir(parents=True)
            (folder / "submission.json").write_text('{"job_id": "99999"}')
        visited = []
        real_walk = os.walk
        def observed_walk(*args, **kwargs):
            for item in real_walk(*args, **kwargs):
                visited.append(Path(item[0]))
                yield item
        with patch("run_management.update_job_status.os.walk", observed_walk):
            rows = discover_submissions(self.root)
        self.assertEqual({row["job_id"] for row in rows}, {"15231", "15228_11", "15228_12"})
        self.assertFalse(any("nested" in path.parts for path in visited))

    def test_queue_states_map_to_rows_and_non_project_jobs_are_ignored(self):
        queue = parse_queue_output(
            "15231|15231|15231|N/A|PENDING||N/A|2026-10-01T14:32:30|(Resources)|train\n"
            "15228_11|15228|15228|11|RUNNING|qdd10nb24a10g1|2026-10-02T01:00:00|2026-10-01T14:31:56|qdd10nb24a10g1|eval\n"
            "99999|99999|99999|N/A|RUNNING|other|N/A|N/A||other\n"
        )
        rows = build_rows(discover_submissions(self.root), queue, {}, accounting_error="sacct unavailable")
        by_id = {row["job_id"]: row for row in rows}
        self.assertEqual(by_id["15231"]["state"], "PENDING")
        self.assertEqual(by_id["15228_11"]["state"], "RUNNING")
        self.assertNotIn("99999", by_id)

    def test_absent_queue_with_unavailable_accounting_is_unknown(self):
        rows = build_rows(discover_submissions(self.root), {}, {}, accounting_error="sacct unavailable")
        self.assertTrue(all(row["state"] == "UNKNOWN" for row in rows))
        self.assertTrue(all(row["reason"] == "not in current queue; accounting unavailable" for row in rows))

    def test_snapshot_writes_csv_and_short_markdown(self):
        def runner(args):
            if args[0] == "squeue":
                return subprocess.CompletedProcess(args, 0,
                    "15228_11|15228|15228|11|RUNNING|qdd10nb24a10g1|2026-10-02T01:00:00|2026-10-01T14:31:56|qdd10nb24a10g1|eval\n",
                    "")
            return subprocess.CompletedProcess(args, 1, "", "accounting unavailable")

        result = update_snapshot(self.root, runner=runner)
        self.assertEqual(result["rows"], 3)
        csv_path = self.root / "control/jobs/current.csv"
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertIn("15228 (array)", (self.root / "control/jobs/current.md").read_text(encoding="utf-8"))
        self.assertNotIn("15228_12|", (self.root / "control/jobs/current.md").read_text(encoding="utf-8"))

    def test_markdown_renderer_has_required_sections(self):
        rows = [{field: "" for field in ("checked_at", "job_id", "array_job_id", "array_index", "task_type", "material", "experiment", "run_id", "basis_type", "basis_num", "submitted_at", "state", "reason", "node", "started_at", "finished_at", "source_record")}]
        rows[0].update({"job_id": "1", "task_type": "training", "material": "CrI3", "run_id": "r", "state": "RUNNING", "node": "n"})
        text = render_markdown(rows, "2026-10-02T00:00:00+00:00")
        for section in ("## Running", "## Pending", "## Recently submitted", "## Unknown / needs checking"):
            self.assertIn(section, text)

    def test_queue_failure_keeps_previous_state_and_timestamp(self):
        previous = [{
            "checked_at": "2026-09-30T00:00:00+00:00", "job_id": "15231", "array_job_id": "",
            "array_index": "", "task_type": "training", "material": "CrI3", "experiment": "exp",
            "run_id": "run", "basis_type": "bessel", "basis_num": "12", "submitted_at": "",
            "state": "RUNNING", "reason": "", "node": "node", "started_at": "", "finished_at": "",
            "source_record": "control/training/exp/run/submission.json",
        }]
        rows = build_rows(discover_submissions(self.root), {}, {}, queue_error="squeue unavailable", previous_rows=previous)
        row = next(item for item in rows if item["job_id"] == "15231")
        self.assertEqual(row["state"], "RUNNING")
        self.assertEqual(row["checked_at"], "2026-09-30T00:00:00+00:00")
        self.assertIn("previous state retained", row["reason"])


if __name__ == "__main__":
    unittest.main()
