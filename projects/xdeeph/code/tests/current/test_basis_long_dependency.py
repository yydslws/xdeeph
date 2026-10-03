import subprocess
import unittest
from unittest.mock import patch

from training import submit_basis_size_long_training as training


class LongDependencyTests(unittest.TestCase):
    def test_failed_parent_is_rejected_before_preparing_files(self):
        spec = training.Spec("CrI3", "completion", "gaussian", 0)
        failed = subprocess.CompletedProcess([], 0, "JobState=FAILED")
        with patch.object(training.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "not usable"):
                training.prepare(spec, "afterok:15291")

    def test_submission_carries_afterok_and_records_it(self):
        spec = training.Spec("CrI3", "completion", "gaussian", 0)
        with patch.object(training, "active_job", return_value=None), \
                patch.object(training.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "15400\n")) as run, \
                patch.object(training, "checkpoint_dirs", return_value=[]), \
                patch.object(training.Path, "read_text", return_value="{}"), \
                patch.object(training.Path, "write_text") as write:
            self.assertEqual(training.submit(spec, "afterok:15291"), "15400")
        self.assertIn("--dependency=afterok:15291", run.call_args.args[0])
        self.assertIn('"dependency": "afterok:15291"', write.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
