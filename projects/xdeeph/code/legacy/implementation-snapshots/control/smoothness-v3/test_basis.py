import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basis import STEPS_RE, basis_points, maximum_channels


class BasisGridTests(unittest.TestCase):
    def test_steps_regex_accepts_v3_log_format(self) -> None:
        self.assertEqual(STEPS_RE.search("About `300` steps per epoch").group(1), "300")
        self.assertEqual(STEPS_RE.search("About 590 steps per epoch").group(1), "590")

    def test_channel_maximum(self) -> None:
        self.assertEqual(maximum_channels("96x0e+72x1e+24x2e+12x3e"), 96)

    def test_grid_for_supported_widths(self) -> None:
        for c in (64, 80, 96):
            points = basis_points({"run_id": "backbone", "net_irreps": f"{c}x0e+4x1e"})
            self.assertEqual(len(points), 7)
            self.assertEqual(points[0]["basis_num"], 0)
            self.assertEqual(points[-1]["basis_num"], 4 * c)
            self.assertEqual(next(point for point in points if point["label"] == "gaussian-c2")["basis_num"], 2 * c)
            self.assertEqual(next(point for point in points if point["label"] == "bessel-c2")["basis_num"], 2 * c)


if __name__ == "__main__":
    unittest.main()
