import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_trains_campaign as campaign


class CampaignTests(unittest.TestCase):
    def test_nibr2_protocol_requires_the_validated_tangent_angles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            (root / "inputs" / "zero").mkdir(parents=True)
            (root / "inputs" / "perturbations").mkdir(parents=True)
            payload = {
                "protocol_version": 5,
                "tangent_angles_deg": [5.0, 10.0, 20.0],
                "radial_step_multipliers": [0.1, 0.25, 0.5],
                "profiles": {
                    "zero": {"input_dir": str(root / "inputs" / "zero")},
                    "perturbations": {"input_dir": str(root / "inputs" / "perturbations")},
                },
            }
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            campaign.validate_nibr2_protocol(manifest, root)
            payload["tangent_angles_deg"] = None
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "explicit tangent angles"):
                campaign.validate_nibr2_protocol(manifest, root)

    def test_controller_uses_shared_paths_and_campaign_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with patch.object(campaign, "root", return_value=root):
                path = campaign.write_controller("CrI3", "basis-gaussian-n32", "launch")
            text = path.read_text(encoding="utf-8")
            self.assertIn("SMOOTHNESS_EVALUATION_ROOT", text)
            self.assertIn("MPLCONFIGDIR=/share/lws/projects/xdeeph/tmp/matplotlib", text)
            self.assertIn("#SBATCH --chdir=/share/lws/projects/xdeeph", text)
            self.assertNotIn("/home/lws", text)

    def test_score_controller_is_cpu_only_on_node_ten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with patch.object(campaign, "root", return_value=root):
                path = campaign.write_controller("CrI3", "basis-gaussian-n32", "final-score")
            text = path.read_text(encoding="utf-8")
            self.assertIn("#SBATCH --nodelist=qdd10nb24a10g1", text)
            self.assertIn("#SBATCH --cpus-per-task=1", text)
            self.assertIn("#SBATCH --mem=15500M", text)
            self.assertIn('export CUDA_VISIBLE_DEVICES=""', text)
            self.assertNotIn("--gres", text)

    def test_score_controller_can_replace_an_obsolete_generated_script(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with patch.object(campaign, "root", return_value=root):
                path = campaign.write_controller("NiBr2", "basis-bessel-n64", "zero-score")
                path.write_text("obsolete\n", encoding="utf-8")
                replaced = campaign.write_controller("NiBr2", "basis-bessel-n64", "zero-score", overwrite=True)
            self.assertEqual(path, replaced)
            self.assertIn("CUDA_VISIBLE_DEVICES", replaced.read_text(encoding="utf-8"))

    def test_resubmit_score_rejects_non_score_stage(self) -> None:
        with self.assertRaisesRegex(ValueError, "Only score controllers"):
            campaign.resubmit_score("CrI3", "basis-gaussian-n32", "launch", "1", "2")

    def test_resubmit_score_requires_complete_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with (
                patch.object(campaign, "root", return_value=root),
                patch.object(campaign, "complete_outputs", return_value=False),
            ):
                with self.assertRaisesRegex(RuntimeError, "inference is incomplete"):
                    campaign.resubmit_score("CrI3", "basis-gaussian-n32", "zero-score", "1")

    def test_resubmit_score_rejects_completed_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with patch.object(campaign, "root", return_value=root):
                campaign.record("CrI3", "trial", status="complete")
                with self.assertRaisesRegex(RuntimeError, "already complete"):
                    campaign.resubmit_score("CrI3", "trial", "zero-score", "1")

    def test_resubmit_score_records_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            with (
                patch.object(campaign, "root", return_value=root),
                patch.object(campaign, "complete_outputs", return_value=True),
                patch.object(campaign, "queued_controller", return_value=None),
                patch.object(campaign, "submit_stage", return_value="8"),
            ):
                self.assertEqual(campaign.resubmit_score("CrI3", "trial", "zero-score", "7"), "8")
            record = __import__("json").loads((root / "controllers" / "trial.json").read_text())
            self.assertEqual(record["recovery_history"][0]["previous_job"], "7")
            self.assertEqual(record["recovery_history"][0]["replacement_job"], "8")

    def test_retry_launch_rejects_existing_zero_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            (root / "jobs" / "trial" / "zero").mkdir(parents=True)
            with (
                patch.object(campaign, "root", return_value=root),
                patch.object(campaign, "initialize"),
                patch.object(campaign, "paired_checkpoint", return_value=True),
                patch.object(campaign, "queued_controller", return_value=None),
                patch.object(campaign, "queued_job", return_value=None),
                patch.object(campaign, "complete_outputs", return_value=False),
            ):
                with self.assertRaisesRegex(RuntimeError, "Existing incomplete zero"):
                    campaign.retry_launch("NiBr2", "trial", "7")

    def test_paired_checkpoint_requires_matching_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            legacy = Path(temporary)
            model = legacy / "CrI3" / "runs-v3" / "trial" / "outputs" / "stamp" / "model"
            (model / "params" / "best.pytree" / "epoch_1").mkdir(parents=True)
            (model / "states" / "best.pytree" / "epoch_2").mkdir(parents=True)
            with patch.object(campaign, "LEGACY", legacy):
                self.assertFalse(campaign.paired_checkpoint("CrI3", "trial"))
            (model / "states" / "best.pytree" / "epoch_1").mkdir()
            with patch.object(campaign, "LEGACY", legacy):
                self.assertTrue(campaign.paired_checkpoint("CrI3", "trial"))


if __name__ == "__main__":
    unittest.main()
