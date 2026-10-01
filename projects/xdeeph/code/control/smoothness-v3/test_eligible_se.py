import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eligible_se


class EligibleSelectionTests(unittest.TestCase):
    def test_selection_groups_by_runtime_and_budget(self) -> None:
        rows = [
            {"run_id": "best", "status": "done", "val_mae": "1.0", "runtime_id": "a", "budget": "10"},
            {"run_id": "boundary", "status": "done", "val_mae": "1.1", "runtime_id": "a", "budget": "10"},
            {"run_id": "outside", "status": "done", "val_mae": "1.101", "runtime_id": "a", "budget": "10"},
            {"run_id": "other", "status": "done", "val_mae": "2.0", "runtime_id": "b", "budget": "10"},
            {"run_id": "failed", "status": "failed", "val_mae": "0.1", "runtime_id": "a", "budget": "10"},
            {"run_id": "pending", "status": "pending", "val_mae": "0.1", "runtime_id": "a", "budget": "10"},
        ]
        groups = eligible_se.eligible_groups(rows)
        self.assertEqual([[run["run_id"] for run in group["runs"]] for group in groups], [["best", "boundary"], ["other"]])

    def test_incomplete_profile_is_archived_before_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "jobs" / "run" / "perturbations"
            profile.mkdir(parents=True)
            (profile / "partial.txt").write_text("partial", encoding="utf-8")
            with patch.object(eligible_se, "evaluation_root", return_value=root), \
                 patch.object(eligible_se.basis_se, "complete_outputs", return_value=False):
                archive = eligible_se.archive_incomplete("CrI3", "run", "perturbations")
            self.assertIsNotNone(archive)
            self.assertTrue((archive / "partial.txt").is_file())
            self.assertFalse(profile.exists())

    def test_active_inference_is_not_archived_or_resubmitted(self) -> None:
        with patch.object(eligible_se, "score_complete", return_value=False), \
             patch.object(eligible_se.basis_se, "submitted_job", side_effect=["42", None]), \
             patch.object(eligible_se, "archive_incomplete") as archive:
            result = eligible_se.schedule_run("CrI3", "run")
        self.assertEqual(result["state"], "active")
        archive.assert_not_called()


if __name__ == "__main__":
    unittest.main()
