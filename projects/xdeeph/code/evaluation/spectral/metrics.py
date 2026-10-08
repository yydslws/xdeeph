"""Signed FFT, replicate noise and curve diagnostics; no inference or file I/O."""

from __future__ import annotations

import numpy as np

PROTOCOL_ID = "spec-rough-v1"
N_STATES = 72


def _finite(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "biufc" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def _trajectory(trajectory, angles_deg):
    values = _finite(trajectory, "trajectory").astype(np.complex128)
    angles = _finite(angles_deg, "angles_deg")
    if angles.ndim != 1 or np.iscomplexobj(angles):
        raise ValueError("angles_deg must be a real vector")
    if values.ndim < 2 or values.shape[0] not in (72, 73):
        raise ValueError("trajectory must have shape (72, ...) or (73, ...)")
    expected = np.arange(values.shape[0], dtype=float) * 5.0
    if angles.shape != expected.shape or not np.allclose(angles, expected, rtol=0, atol=1e-10):
        raise ValueError("angles must be ordered 0, 5, ..., 355, optionally followed by 360")
    return values


def power_spectrum(trajectory, angles_deg):
    """Return power[0:37] (DC included), signed orders and closure diagnostics.

    The trailing axes identify aligned matrix elements; their order must remain
    fixed across states. An empty trailing dimension denotes an empty partition.
    """
    values = _trajectory(trajectory, angles_deg)
    orders = np.rint(np.fft.fftfreq(N_STATES) * N_STATES).astype(int)
    coefficients = np.fft.fft(values[:N_STATES], axis=0) / N_STATES
    signed_power = np.sum(np.abs(coefficients) ** 2, axis=tuple(range(1, values.ndim)))
    power = np.bincount(np.abs(orders), weights=signed_power, minlength=37)
    closure = float(np.linalg.norm((values[72] - values[0]).ravel())) if len(values) == 73 else None
    if not np.all(np.isfinite(power)) or (closure is not None and not np.isfinite(closure)):
        raise ValueError("power or closure overflowed; rescale the input")
    empty = values[0].size == 0
    return {
        "protocol_id": PROTOCOL_ID, "status": "unavailable" if empty else "available",
        "reason": "empty_partition" if empty else None,
        "orders": np.arange(37), "signed_orders": orders,
        "signed_power": signed_power, "power": power,
        "element_count": values[0].size, "closure_error": closure,
    }


def replicate_spectra(a, b, angles_deg):
    """Average replicate powers, and estimate single-replicate noise from a-b.

    Arrays have no element identifiers: callers must align matrix elements and
    independently validate inference metadata before calling this function.
    """
    a = _trajectory(a, angles_deg)
    b = _trajectory(b, angles_deg)
    if a.shape != b.shape:
        raise ValueError("replicates must have identical shapes and element ordering")
    sa, sb = power_spectrum(a, angles_deg), power_spectrum(b, angles_deg)
    difference = power_spectrum(a - b, angles_deg)
    return {
        "protocol_id": PROTOCOL_ID, "status": sa["status"], "reason": sa["reason"],
        "orders": sa["orders"], "P": sa["power"] / 2.0 + sb["power"] / 2.0,
        "N": difference["power"] / 2.0, "element_count": sa["element_count"],
        "closure_error_a": sa["closure_error"], "closure_error_b": sb["closure_error"],
        "zero_repeat_difference": float(np.linalg.norm((a[0] - b[0]).ravel())),
    }


def _spectrum(value, name):
    result = _finite(value, name)
    if result.shape != (37,) or np.iscomplexobj(result) or np.any(result < 0):
        raise ValueError(f"{name} must be a nonnegative real power vector of length 37")
    result = result.astype(np.float64)
    if not np.isfinite(np.sum(result)):
        raise ValueError(f"{name} total power overflowed")
    return result


def curve_metrics(P, N, *, K, plateau_band):
    """Compute candidates, not a detection decision; bounds are inclusive.

    Empty partitions must be handled using the spectrum's status by the caller.
    A bare all-zero spectrum cannot distinguish an empty partition from a
    constant response and is classified as no_directional_response.
    """
    P, N = _spectrum(P, "P"), _spectrum(N, "N")
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or not 0 <= K <= 35:
        raise ValueError("K must be an integer in [0, 35]")
    if not isinstance(plateau_band, (tuple, list)) or len(plateau_band) != 2:
        raise ValueError("plateau_band must be (inclusive_start, inclusive_end)")
    lo, hi = plateau_band
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (lo, hi)) or not 1 <= lo <= hi <= 35:
        raise ValueError("plateau_band must lie within orders 1..35 (exclude Nyquist)")
    total, high_P, high_N = float(P[1:].sum()), float(P[K + 1:].sum()), float(N[K + 1:].sum())
    result = {
        "protocol_id": PROTOCOL_ID, "K": int(K), "plateau_band": (int(lo), int(hi)),
        "status": "available", "reason": None, "E": None,
        "rho_candidate": max(0.0, high_P - high_N) / total if total > 0 else None,
        "total_response_power": total, "high_power": high_P, "high_noise_power": high_N,
        "high_frequency_energy_fraction": high_P / total if total > 0 else None,
        "low_order_energy_fraction": float(P[1:3].sum() / total) if total > 0 else None,
        "gamma": None, "gamma_reason": None, "k_knee": None,
        "plateau_ratio": None, "plateau_flag": None, "plateau_reason": None,
    }
    if total == 0:
        result.update(status="unavailable", reason="no_directional_response")
    elif high_N == 0:
        result.update(status="unavailable", reason="noise_not_estimated")
    else:
        E = high_P / high_N
        if not np.isfinite(E):
            result.update(status="unavailable", reason="nonfinite_noise_ratio")
        else:
            result.update(E=E, rho_candidate=max(0.0, high_P - high_N) / total)

    plateau_P, plateau_N = float(P[lo:hi + 1].mean()), float(N[lo:hi + 1].mean())
    if plateau_N == 0:
        result["plateau_reason"] = "noise_not_estimated"
    else:
        ratio = plateau_P / plateau_N
        if np.isfinite(ratio):
            result.update(plateau_ratio=ratio, plateau_flag=bool(ratio < 1 / 3 or ratio > 3))
        else:
            result.update(plateau_flag=True, plateau_reason="nonfinite_noise_ratio")

    knees = np.flatnonzero(P[1:36] / 3 < N[1:36]) + 1
    if not knees.size:
        result["gamma_reason"] = "no_knee"
    else:
        knee = int(knees[0])
        result["k_knee"] = knee
        fit_power = P[1:knee]
        if fit_power.size < 3:
            result["gamma_reason"] = "insufficient_fit_points"
        elif np.any(fit_power <= 0):
            result["gamma_reason"] = "nonpositive_fit_power"
        else:
            result["gamma"] = float(abs(np.polyfit(np.arange(1, knee), np.log(fit_power), 1)[0]))
    return result
