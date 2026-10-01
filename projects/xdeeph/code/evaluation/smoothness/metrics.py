#!/home/lws/software/env/DeepH-pack-v3/bin/python
"""Smoothness Error primitives for magnetic-moment finite differences."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import numpy as np


EPSILON = 1e-12


def frobenius(value: np.ndarray) -> float:
    """Return a float64 Frobenius norm for a real or complex Hamiltonian block."""
    return float(np.sqrt(np.sum(np.abs(value) ** 2, dtype=np.float64)))


def centered_derivative(plus: np.ndarray, minus: np.ndarray, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("Centered finite-difference step must be positive")
    if plus.shape != minus.shape:
        raise ValueError("Centered finite-difference arrays must have matching shapes")
    return (plus - minus) / (2.0 * step)


def signal_strength(derivative_small: np.ndarray, derivative_large: np.ndarray) -> float:
    """Mean derivative norm used to normalize a relative difference."""
    if derivative_small.shape != derivative_large.shape:
        raise ValueError("Derivative arrays must have matching shapes")
    return 0.5 * (frobenius(derivative_small) + frobenius(derivative_large))


def relative_difference(derivative_small: np.ndarray, derivative_large: np.ndarray) -> float:
    """Relative disagreement between two derivative estimates."""
    signal = signal_strength(derivative_small, derivative_large)
    return frobenius(derivative_small - derivative_large) / (signal + EPSILON)


def one_sided_derivatives(center: np.ndarray, plus: np.ndarray, minus: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    if step <= 0:
        raise ValueError("One-sided finite-difference step must be positive")
    return (plus - center) / step, (center - minus) / step


def local_smoothness(kink_error: float, convergence_errors: list[float]) -> float:
    return max(kink_error, *convergence_errors)


def mean_se(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty SE collection")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def magnetic_response_gain(center: np.ndarray, samples: np.ndarray, magnitude_deltas: np.ndarray) -> float:
    """Return RMS Hamiltonian response per RMS magnetic-moment change.

    ``samples`` contains nonzero radial perturbations and ``magnitude_deltas``
    contains the corresponding changes in ``|m|``.  The quotient is a physical
    response strength, so unlike a Taylor residual it is not normalized by the
    Hamiltonian response and must not be ranked as a lower-is-better metric.
    """
    if samples.ndim < 1 or samples.shape[0] != len(magnitude_deltas):
        raise ValueError("Response samples and magnitude deltas must have matching leading dimensions")
    if not samples.shape[0] or center.shape != samples.shape[1:]:
        raise ValueError("Response samples must be non-empty and match the center shape")
    deltas = np.asarray(magnitude_deltas, dtype=np.float64)
    if not np.all(np.isfinite(deltas)) or np.any(deltas <= 0):
        raise ValueError("Magnitude deltas must be finite and strictly positive")
    differences = samples - center
    if not np.all(np.isfinite(differences)):
        raise ValueError("Hamiltonian response samples must be finite")
    response_squared = np.sum(np.abs(differences).reshape(differences.shape[0], -1) ** 2, axis=1, dtype=np.float64)
    return magnetic_response_gain_from_norms(response_squared, deltas)


def magnetic_response_gain_from_norms(response_squared: np.ndarray, magnitude_deltas: np.ndarray) -> float:
    """Aggregate response gain from per-sample squared Frobenius norms."""
    response_squared = np.asarray(response_squared, dtype=np.float64)
    deltas = np.asarray(magnitude_deltas, dtype=np.float64)
    if response_squared.ndim != 1 or response_squared.shape != deltas.shape or not response_squared.size:
        raise ValueError("Response norms and magnitude deltas must be non-empty one-dimensional arrays")
    if not np.all(np.isfinite(response_squared)) or np.any(response_squared < 0):
        raise ValueError("Squared response norms must be finite and nonnegative")
    if not np.all(np.isfinite(deltas)) or np.any(deltas <= 0):
        raise ValueError("Magnitude deltas must be finite and strictly positive")
    numerator = float(np.sqrt(np.mean(response_squared)))
    denominator = float(np.sqrt(np.mean(deltas ** 2)))
    if not np.isfinite(denominator) or denominator <= EPSILON:
        raise ValueError("Magnetic-moment magnitude changes must have a nonzero RMS")
    gain = numerator / denominator
    if not np.isfinite(gain):
        raise ValueError("Magnetic response gain is not finite")
    return float(gain)


def taylor_residual(center: np.ndarray, samples: np.ndarray, steps: np.ndarray) -> tuple[float, float, float]:
    """Fit H(s) - H(0) with s, s^2, s^3 and return its normalized residual.

    ``samples`` contains the six signed perturbation Hamiltonians along one
    direction. The fit is per Hamiltonian entry while its residual is measured
    jointly with a Frobenius norm, so large physical response is normalized out.
    """
    if samples.ndim < 1 or samples.shape[0] != len(steps):
        raise ValueError("Taylor samples and signed steps must have matching leading dimensions")
    if len(steps) < 3 or not np.all(np.isfinite(steps)) or np.any(steps == 0):
        raise ValueError("Taylor fitting requires at least three finite, nonzero steps")
    if center.shape != samples.shape[1:]:
        raise ValueError("Taylor center and sample shapes must match")

    design = np.column_stack((steps, steps**2, steps**3))
    values = samples.reshape(len(steps), -1) - center.reshape(1, -1)
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != design.shape[1]:
        raise RuntimeError("Taylor design matrix is rank deficient")
    residual = values - design @ coefficients
    residual_norm = frobenius(residual)
    response_norm = frobenius(values)
    return residual_norm / (response_norm + EPSILON), residual_norm, response_norm


def signal_to_noise(response_norm: float, zero_noise_norm: float, sample_count: int) -> float:
    """Return six-point response SNR without changing the Taylor residual."""
    if sample_count <= 0:
        raise ValueError("SNR sample count must be positive")
    if response_norm < 0 or zero_noise_norm < 0:
        raise ValueError("SNR norms must be nonnegative")
    return response_norm / (np.sqrt(sample_count) * zero_noise_norm + EPSILON)
