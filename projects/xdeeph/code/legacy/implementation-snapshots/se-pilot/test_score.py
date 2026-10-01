"""Focused numerical checks for the legacy-pilot SE definition."""

import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import EPSILON, frobenius


def se(left: np.ndarray, right: np.ndarray) -> float:
    return frobenius(left - right) / (0.5 * (frobenius(left) + frobenius(right)) + EPSILON)


class SmoothnessErrorTests(unittest.TestCase):
    def test_constant_hamiltonian(self) -> None:
        self.assertEqual(se(np.zeros((2, 3)), np.zeros((2, 3))), 0.0)

    def test_linear_response_is_scale_consistent(self) -> None:
        slope = np.array([[1.0, -2.0], [3.0, 4.0]])
        self.assertLess(se(slope, slope), 1e-14)

    def test_response_amplitude_does_not_change_se(self) -> None:
        low = np.array([[1.0, 2.0]])
        high = low * 1e6
        self.assertAlmostEqual(se(low, low * 0.9), se(high, high * 0.9))


if __name__ == "__main__":
    unittest.main()
