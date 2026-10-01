
import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))

import unittest

from evaluation.smoothness.ranking import MAIN_METRIC, rank_rows


class RankingTests(unittest.TestCase):
    def test_tangent_is_primary_after_accuracy_gate(self) -> None:
        rows = [
            {"model_id": "mae-best", "val_mae": "1.0", "se_full": "9.0", "se_tangent": "3.0"},
            {"model_id": "tangent-best", "val_mae": "1.1", "se_full": "1.0", "se_tangent": "1.0"},
            {"model_id": "outside-gate", "val_mae": "2.0", "se_full": "0.1", "se_tangent": "0.1"},
            {"model_id": "missing-tangent", "val_mae": "1.0", "se_full": "0.2", "se_tangent": ""},
        ]
        self.assertEqual(MAIN_METRIC, "se_tangent")
        ranked = rank_rows(rows, {"mae-best", "tangent-best"})
        self.assertEqual([row["model_id"] for row in ranked], ["tangent-best", "mae-best", "outside-gate", "missing-tangent"])


if __name__ == "__main__":
    unittest.main()
