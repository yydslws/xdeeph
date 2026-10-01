import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retry_training


class RetryStorageTests(unittest.TestCase):
    def test_parses_standard_sbatch_response(self) -> None:
        self.assertEqual(retry_training.parse_job_id("Submitted batch job 13509\n"), "13509")

    def test_failed_outputs_are_archived_and_replaced_with_share_link(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "root"
            share = Path(temporary) / "share"
            source = root / "CrI3" / "runs-v3" / "basis-bessel-c3" / "outputs"
            source.mkdir(parents=True)
            (source / "checkpoint").write_text("partial", encoding="utf-8")
            with patch.object(retry_training, "ROOT", root), patch.object(retry_training, "SHARE_ROOT", share):
                target = retry_training.archive_outputs("CrI3", "basis-bessel-c3", "13399")
            self.assertTrue((share / "CrI3" / "retries" / "basis-bessel-c3" / "failed-13399" / "outputs" / "checkpoint").is_file())
            self.assertTrue(source.is_symlink())
            self.assertEqual(source.resolve(), target.resolve())


if __name__ == "__main__":
    unittest.main()
