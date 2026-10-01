import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basis_se


class ZeroGateTests(unittest.TestCase):
    def test_submitted_job_requires_exact_material_qualified_name(self) -> None:
        completed = type("Completed", (), {"stdout": "20|xDeepH-v3-smoothness-CrI3-irreps-wide-zero\n21|xDeepH-v3-smoothness-NiBr2-irreps-wide-zero\n"})()
        with patch.object(basis_se.subprocess, "run", return_value=completed):
            self.assertEqual(basis_se.submitted_job("NiBr2", "irreps-wide", "zero"), "21")

    def test_submit_forwards_material_to_controller_script(self) -> None:
        completed = type("Completed", (), {"stdout": "42\n"})()
        with patch.object(basis_se.subprocess, "run", return_value=completed) as run:
            job = basis_se.submit(Path("/tmp/controller.sh"), "CrI3", dependency="afterok:41")
        self.assertEqual(job, "42")
        self.assertEqual(run.call_args.args[0], ["sbatch", "--parsable", "--job-name=xDeepH-v3-smoothness-CrI3-controller", "--dependency=afterok:41", "/tmp/controller.sh", "CrI3"])

    def test_zero_scoring_precedes_perturbation_submission(self) -> None:
        events = []
        points = [{"run_id": "first"}, {"run_id": "second"}]

        def complete(material, run_id, profile):
            events.append(("complete", run_id, profile))
            return True

        def score(command, check):
            events.append(("score", command[3]))

        def submit(material):
            events.append(("submit", material))

        with patch.object(basis_se, "candidates", return_value=points), \
             patch.object(basis_se, "complete_outputs", side_effect=complete), \
             patch.object(basis_se.subprocess, "run", side_effect=score), \
             patch.object(basis_se, "submit_perturb", side_effect=submit):
            basis_se.record_zero_then_submit_perturb("CrI3")

        self.assertEqual(events[-1], ("submit", "CrI3"))
        self.assertEqual([event for event in events if event[0] == "score"], [("score", "first"), ("score", "second")])

    def test_incomplete_zero_blocks_perturbation_submission(self) -> None:
        with patch.object(basis_se, "candidates", return_value=[{"run_id": "first"}]), \
             patch.object(basis_se, "complete_outputs", return_value=False), \
             patch.object(basis_se, "submit_perturb") as submit:
            with self.assertRaisesRegex(RuntimeError, "Incomplete zero"):
                basis_se.record_zero_then_submit_perturb("CrI3")
        submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
