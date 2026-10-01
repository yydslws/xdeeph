#!/usr/bin/env python3
"""Offline metrics and aggregation for the directional smoothness benchmark.

The module intentionally has no dependency on the formal smoothness scorer.  It
accepts already unpacked Hamiltonian responses with shape ``(n_state, ...)`` and
keeps all reductions explicit so the resulting CSV files are auditable.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


EPS = 1.0e-12
LOCAL_SCALES_DEG = (2.5, 5.0, 10.0, 20.0)
FOURIER_LOW_ORDER = 4
FOURIER_HIGH_CUTOFF = 5
FULL_ROTATION_STEP_DEG = 5.0
TANGENT_AZIMUTHS_DEG = (0.0, 45.0, 90.0, 135.0)
BENCHMARK_PROTOCOL_ID = "directional-response-v1"


def frobenius(value: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.abs(np.asarray(value)) ** 2, dtype=np.float64)))


def _unit(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (3,) or not np.isfinite(norm) or norm <= EPS:
        raise ValueError("magnetic moment vector must be a finite nonzero 3-vector")
    return vector / norm


def tangent_basis(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic orthonormal tangent vectors for one moment."""
    radial = _unit(reference)
    axis = np.eye(3)[int(np.argmin(np.abs(np.eye(3) @ radial)))]
    first = axis - radial * float(np.dot(axis, radial))
    first /= np.linalg.norm(first)
    second = np.cross(radial, first)
    second /= np.linalg.norm(second)
    return first, second


def rotate_direction(reference: np.ndarray, tangent: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a fixed-magnitude vector along its tangent great circle."""
    vector = np.asarray(reference, dtype=np.float64)
    magnitude = float(np.linalg.norm(vector))
    radial = _unit(vector)
    direction = np.asarray(tangent, dtype=np.float64)
    direction -= radial * float(np.dot(direction, radial))
    direction /= np.linalg.norm(direction)
    angle = np.deg2rad(float(angle_deg))
    return magnitude * (radial * np.cos(angle) + direction * np.sin(angle))


def direction_protocol(reference: np.ndarray, structure_id: str, *,
                       step_deg: float = FULL_ROTATION_STEP_DEG,
                       azimuths_deg: Iterable[float] = TANGENT_AZIMUTHS_DEG) -> dict[str, Any]:
    """Build full-circle and four-direction fixed-magnitude state records."""
    if step_deg <= 0 or 360.0 % step_deg:
        raise ValueError("full rotation step must divide 360 degrees")
    reference = np.asarray(reference, dtype=np.float64)
    first, second = tangent_basis(reference)
    magnitude = float(np.linalg.norm(reference))
    full_angles = [float(index * step_deg) for index in range(int(round(360.0 / step_deg)) + 1)]
    full = [{"structure_id": structure_id, "profile": "full_rotation", "path_id": "full",
             "angle_deg": angle, "vector": rotate_direction(reference, first, angle).tolist()}
            for angle in full_angles]
    local = []
    for azimuth in azimuths_deg:
        direction = np.cos(np.deg2rad(azimuth)) * first + np.sin(np.deg2rad(azimuth)) * second
        for angle in (0.0, *(-value for value in LOCAL_SCALES_DEG), *LOCAL_SCALES_DEG):
            local.append({"structure_id": structure_id, "profile": "local_tangent",
                          "path_id": f"az{float(azimuth):g}", "azimuth_deg": float(azimuth),
                          "angle_deg": float(angle), "vector": rotate_direction(reference, direction, angle).tolist()})
    records = full + local
    vectors = np.asarray([item["vector"] for item in records])
    if not np.allclose(np.linalg.norm(vectors, axis=1), magnitude, rtol=1e-10, atol=1e-10):
        raise AssertionError("direction protocol changed magnetic-moment magnitude")
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {"protocol_id": BENCHMARK_PROTOCOL_ID, "structure_id": structure_id,
            "magnitude": magnitude, "reference": reference.tolist(),
            "tangent_basis": [first.tolist(), second.tolist()],
            "full_step_deg": step_deg, "local_scales_deg": list(LOCAL_SCALES_DEG),
            "azimuths_deg": [float(value) for value in azimuths_deg], "records": records,
            "records_digest": hashlib.sha256(payload).hexdigest()}


def validate_fixed_magnitude(vectors: np.ndarray, magnitude: float, *, atol: float = 1e-8) -> None:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("direction vectors must be a finite (n, 3) array")
    if not np.allclose(np.linalg.norm(values, axis=1), magnitude, atol=atol, rtol=0.0):
        raise ValueError("direction protocol contains a magnetic-moment magnitude change")


def response_curve(center: np.ndarray, trajectory: np.ndarray, angles_deg: Iterable[float]) -> dict[str, Any]:
    angles = np.asarray(list(angles_deg), dtype=float)
    values = np.asarray(trajectory)
    if values.ndim < 2 or values.shape[0] != angles.size or values.shape[1:] != np.asarray(center).shape:
        raise ValueError("trajectory and angle count do not match")
    amplitudes = response_norms(np.asarray(center), values)
    return {"angles_deg": angles.tolist(), "amplitude": amplitudes.tolist(),
            "summary": summary(amplitudes)}


def partition_response_curve(center: np.ndarray, trajectory: np.ndarray,
                             masks: Mapping[str, np.ndarray], angles_deg: Iterable[float]) -> dict[str, Any]:
    values = np.asarray(trajectory)
    base = np.asarray(center)
    result = {}
    for name, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != base.shape or not np.any(mask):
            result[name] = {"status": "unavailable", "reason": "empty_or_mismatched_partition"}
            continue
        result[name] = response_curve(base[mask], values[(...,) + (mask,)], angles_deg)
    return result


def local_smoothness_profile(samples_by_step: Mapping[float, np.ndarray], center: np.ndarray) -> dict[str, Any]:
    """Evaluate the three local methods from signed angle samples."""
    steps = sorted(float(value) for value in samples_by_step)
    required = {-20.0, -10.0, -5.0, -2.5, 2.5, 5.0, 10.0, 20.0}
    if not required.issubset(samples_by_step):
        return {"status": "unavailable", "reason": "missing_local_scales", "available_steps_deg": steps}
    values = {float(key): np.asarray(value) for key, value in samples_by_step.items()}
    taylor = {}
    derivative = {}
    interpolation = {}
    for h in (5.0, 10.0):
        selected = np.stack([values[step] for step in (-h, -h / 2.0, h / 2.0, h)])
        selected_steps = np.asarray([-h, -h / 2.0, h / 2.0, h])
        taylor[str(h)] = taylor_residual(center, selected, selected_steps)
        derivative[str(h)] = derivative_consistency(values[h], values[-h], values[h / 2.0], values[-h / 2.0], h)
    side = np.stack([values[step] for step in (-20.0, -10.0, -5.0, 5.0, 10.0, 20.0)])
    interpolation["5"] = local_interpolation_error(center, side, np.asarray([5.0, 10.0, 20.0]))[0]
    return {"status": "complete", "taylor_residual": taylor,
            "derivative_consistency": derivative, "interpolation_error": interpolation}


def _finite(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def summary(values: Iterable[float]) -> dict[str, float]:
    data = _finite(np.asarray(list(values), dtype=np.float64), "metric values").reshape(-1)
    if not data.size:
        raise ValueError("cannot summarize an empty collection")
    return {
        "mean": float(np.mean(data)),
        "median": float(np.median(data)),
        "p90": float(np.percentile(data, 90.0)),
        "max": float(np.max(data)),
    }


def response_norms(center: np.ndarray, samples: np.ndarray) -> np.ndarray:
    center = np.asarray(center)
    samples = np.asarray(samples)
    if samples.ndim < 1 or samples.shape[1:] != center.shape:
        raise ValueError("samples must have center shape after the leading axis")
    return np.sqrt(np.sum(np.abs(samples - center) ** 2, axis=tuple(range(1, samples.ndim)), dtype=np.float64))


def polynomial_residual(
    center: np.ndarray,
    samples: np.ndarray,
    steps: np.ndarray,
    *,
    degree: int = 3,
    normalization: str = "response",
    global_scale: float | None = None,
) -> tuple[float, float, float]:
    """Fit a low-order directional polynomial and return score/residual/scale."""
    center = np.asarray(center)
    samples = _finite(np.asarray(samples), "samples")
    steps = _finite(np.asarray(steps, dtype=np.float64), "steps")
    if samples.ndim < 2 or samples.shape[0] != steps.size or samples.shape[1:] != center.shape:
        raise ValueError("center, samples and steps have incompatible shapes")
    if np.any(steps == 0.0) or degree < 1 or steps.size <= degree:
        raise ValueError("invalid polynomial fit inputs")
    design = np.column_stack([steps ** power for power in range(1, degree + 1)])
    values = samples.reshape(samples.shape[0], -1) - center.reshape(1, -1)
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != degree:
        raise ValueError("polynomial design matrix is rank deficient")
    residual = values - design @ coefficients
    residual_norm = frobenius(residual)
    response_norm = frobenius(values)
    if normalization == "response":
        scale = response_norm
    elif normalization == "global":
        if global_scale is None or not np.isfinite(global_scale) or global_scale <= 0:
            raise ValueError("global normalization requires a positive global scale")
        scale = float(global_scale)
    elif normalization == "absolute":
        scale = 1.0
    else:
        raise ValueError(f"unknown normalization: {normalization}")
    return residual_norm / (scale + EPS), residual_norm, response_norm


def taylor_residual(center: np.ndarray, samples: np.ndarray, steps: np.ndarray, normalization: str = "response", global_scale: float | None = None) -> float:
    return polynomial_residual(center, samples, steps, degree=3, normalization=normalization, global_scale=global_scale)[0]


def centered_derivative(plus: np.ndarray, minus: np.ndarray, step_deg: float) -> np.ndarray:
    if step_deg <= 0 or np.asarray(plus).shape != np.asarray(minus).shape:
        raise ValueError("invalid centered difference inputs")
    return (np.asarray(plus) - np.asarray(minus)) / (2.0 * np.deg2rad(step_deg))


def derivative_consistency(plus_h: np.ndarray, minus_h: np.ndarray, plus_half: np.ndarray, minus_half: np.ndarray, h_deg: float, normalization: str = "response") -> float:
    coarse = centered_derivative(plus_h, minus_h, h_deg)
    fine = centered_derivative(plus_half, minus_half, h_deg / 2.0)
    difference = frobenius(coarse - fine)
    if normalization == "response":
        scale = 0.5 * (frobenius(coarse) + frobenius(fine))
    elif normalization == "absolute":
        scale = 1.0
    else:
        raise ValueError("derivative consistency supports response or absolute normalization")
    return difference / (scale + EPS)


def local_interpolation_error(center: np.ndarray, side_samples: np.ndarray, offsets_deg: np.ndarray, *, normalization: str = "response", global_scale: float | None = None) -> tuple[float, float]:
    """Predict the held-out center from symmetric +/- h, +/-2h, +/-3h points."""
    offsets_deg = _finite(np.asarray(offsets_deg, dtype=np.float64), "offsets_deg")
    side_samples = _finite(np.asarray(side_samples), "side_samples")
    if offsets_deg.size != 3 or side_samples.shape[0] != 6:
        raise ValueError("interpolation needs six side samples")
    steps = np.concatenate((-offsets_deg[:3][::-1], offsets_deg[:3]))
    values = side_samples.reshape(6, -1)
    design = np.column_stack([np.ones(6), steps, steps**2, steps**3])
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != 4:
        raise ValueError("interpolation design is rank deficient")
    predicted = coefficients[0].reshape(center.shape)
    error = frobenius(predicted - center)
    if normalization == "response":
        scale = frobenius(side_samples - center)
    elif normalization == "global":
        if global_scale is None or global_scale <= 0:
            raise ValueError("global normalization requires a positive scale")
        scale = float(global_scale)
    elif normalization == "absolute":
        scale = 1.0
    else:
        raise ValueError(f"unknown normalization: {normalization}")
    return error / (scale + EPS), error


def fourier_metrics(trajectory: np.ndarray, *, low_order: int = FOURIER_LOW_ORDER, high_cutoff: int = FOURIER_HIGH_CUTOFF) -> dict[str, float]:
    """Return directional spectral-complexity metrics for a periodic trajectory."""
    values = _finite(np.asarray(trajectory), "trajectory")
    if values.ndim < 2 or values.shape[0] < 8:
        raise ValueError("a periodic trajectory needs at least eight states")
    # Hamiltonian blocks are commonly complex-valued.  ``rfft`` rejects
    # complex input, while the full FFT preserves the same spectral-energy
    # diagnostic for both real and complex trajectories.
    spectrum = np.fft.fft(values, axis=0) if np.iscomplexobj(values) else np.fft.rfft(values, axis=0)
    energy = np.sum(np.abs(spectrum) ** 2, axis=tuple(range(1, spectrum.ndim)), dtype=np.float64)
    non_dc = energy[1:]
    total = float(np.sum(non_dc))
    if total <= EPS:
        return {"high_frequency_energy_fraction": 0.0, "spectral_entropy": 0.0, "low_order_reconstruction_residual": 0.0}
    modes = np.arange(1, energy.size)
    high = float(np.sum(energy[high_cutoff:])) / total
    probabilities = non_dc / total
    entropy = max(0.0, float(-np.sum(probabilities * np.log(probabilities + EPS)) / np.log(max(2, probabilities.size))))
    retained = np.zeros_like(spectrum)
    retained[: min(low_order + 1, retained.shape[0])] = spectrum[: min(low_order + 1, retained.shape[0])]
    reconstruction = np.fft.irfft(retained, n=values.shape[0], axis=0)
    residual = frobenius(values - reconstruction) / (frobenius(values - np.mean(values, axis=0)) + EPS)
    return {
        "high_frequency_energy_fraction": high,
        "spectral_entropy": entropy,
        "low_order_reconstruction_residual": residual,
    }


def geometry_metrics(trajectory: np.ndarray) -> dict[str, float]:
    """Geometry diagnostics designed to ignore constant smooth curvature."""
    values = _finite(np.asarray(trajectory), "trajectory")
    if values.shape[0] < 8:
        raise ValueError("geometry metrics need at least eight states")
    first = np.roll(values, -1, axis=0) - values
    second = np.roll(first, -1, axis=0) - first
    third = np.roll(second, -1, axis=0) - second
    tangent_norm = np.linalg.norm(first.reshape(first.shape[0], -1), axis=1)
    curvature = np.linalg.norm(second.reshape(second.shape[0], -1), axis=1) / (tangent_norm + EPS)
    curvature_baseline = np.median(curvature)
    arc_mean = float(np.mean(tangent_norm))
    return {
        "tangent_variation": float(np.median(np.linalg.norm(third.reshape(third.shape[0], -1), axis=1)) / (np.median(np.linalg.norm(second.reshape(second.shape[0], -1), axis=1)) + EPS)),
        "curvature_residual": float(np.median(np.abs(curvature - curvature_baseline)) / (abs(curvature_baseline) + EPS)),
        "arc_length_irregularity": float(np.std(tangent_norm) / (arc_mean + EPS)),
    }


def normalization_values(residual: float, response: float, global_scale: float) -> dict[str, float]:
    if global_scale <= 0:
        raise ValueError("global scale must be positive")
    return {
        "response": residual / (response + EPS),
        "global": residual / global_scale,
        "absolute": residual,
    }


def rank_correlation(first: dict[str, float], second: dict[str, float]) -> tuple[float, float]:
    ids = sorted(set(first) & set(second))
    if len(ids) < 2:
        return float("nan"), float("nan")
    a = np.asarray([first[item] for item in ids], dtype=float)
    b = np.asarray([second[item] for item in ids], dtype=float)
    def average_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(values.size, dtype=float)
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and values[order[end]] == values[order[start]]:
                end += 1
            ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
            start = end
        return ranks
    ra = average_ranks(a)
    rb = average_ranks(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        spearman = 1.0 if np.allclose(ra, rb) else 0.0
    else:
        spearman = float(np.corrcoef(ra, rb)[0, 1])
    concordant = discordant = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sign = np.sign((a[i] - a[j]) * (b[i] - b[j]))
            concordant += int(sign > 0)
            discordant += int(sign < 0)
    pairs = concordant + discordant
    kendall = float((concordant - discordant) / pairs) if pairs else 1.0
    return spearman, kendall


def bootstrap_rank_stability(rows: list[dict[str, object]], metric: str, *, samples: int = 1000, seed: int = 42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    structures = sorted({str(row["structure_id"]) for row in rows})
    models = sorted({str(row["model_id"]) for row in rows})
    if not structures or not models:
        raise ValueError("bootstrap requires structure/model rows")
    ranks = {model: [] for model in models}
    for _ in range(samples):
        selected = rng.choice(structures, size=len(structures), replace=True)
        values: dict[str, list[float]] = {model: [] for model in models}
        for structure in selected:
            for row in rows:
                if str(row["structure_id"]) == structure and str(row["metric"]) == metric:
                    values[str(row["model_id"])].append(float(row["value"]))
        order = sorted(models, key=lambda model: (np.mean(values[model]) if values[model] else np.inf, model))
        for rank, model in enumerate(order, start=1):
            ranks[model].append(rank)
    return {model: {"median_rank": float(np.median(values)), "p05": float(np.percentile(values, 5)), "p95": float(np.percentile(values, 95))} for model, values in ranks.items()}


def pareto_front(rows: Iterable[Mapping[str, Any]], objectives: tuple[str, ...] = ("val_mae", "taylor_residual", "derivative_consistency", "interpolation_error")) -> list[dict[str, Any]]:
    """Return non-dominated rows; every objective is minimized independently."""
    usable = [dict(row) for row in rows if all(number is not None for number in (_as_float(row.get(key)) for key in objectives))]
    front = []
    for candidate in usable:
        values = {key: float(candidate[key]) for key in objectives}
        dominated = False
        for other in usable:
            if other is candidate:
                continue
            other_values = {key: float(other[key]) for key in objectives}
            if all(other_values[key] <= values[key] for key in objectives) and any(other_values[key] < values[key] for key in objectives):
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return front


def _as_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def aggregate_metric_rows(rows: Iterable[Mapping[str, Any]], *, group_keys: tuple[str, ...] = ("model_id", "structure_id", "path_id")) -> list[dict[str, Any]]:
    """Aggregate metric observations without collapsing the benchmark dimensions."""
    buckets: dict[tuple[Any, ...], dict[str, list[float]]] = {}
    for row in rows:
        key = tuple(row.get(name, "") for name in group_keys)
        bucket = buckets.setdefault(key, {})
        for name, value in row.items():
            parsed = _as_float(value)
            if parsed is not None:
                bucket.setdefault(name, []).append(parsed)
    output = []
    for key, bucket in sorted(buckets.items(), key=lambda item: tuple(str(x) for x in item[0])):
        row = dict(zip(group_keys, key))
        for name, values in bucket.items():
            stats = summary(values)
            row.update({f"{name}_{stat}": value for stat, value in stats.items()})
            row[f"{name}_count"] = len(values)
        output.append(row)
    return output


def benchmark_report(rows: Iterable[Mapping[str, Any]], *, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build JSON-ready benchmark report data with separate Pareto profiles."""
    records = [dict(row) for row in rows]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        groups.setdefault((str(row.get("experiment_id", "")), str(row.get("run_type", ""))), []).append(row)
    report_groups = []
    for (experiment_id, run_type), group in sorted(groups.items()):
        stability = {}
        for metric in ("taylor_residual", "derivative_consistency", "interpolation_error"):
            if not group or not all(metric in row and "structure_id" in row and "model_id" in row for row in group):
                continue
            stability[metric] = bootstrap_rank_stability(
                [{"model_id": row["model_id"], "structure_id": row["structure_id"], "metric": metric, "value": row[metric]} for row in group], metric
            )
        report_groups.append({"experiment_id": experiment_id, "run_type": run_type,
                              "models": group, "pareto": pareto_front(group), "stability": stability})
    return {"protocol_id": BENCHMARK_PROTOCOL_ID, "metadata": dict(metadata or {}),
            "model_count": len({row.get("model_id") for row in records}),
            "groups": report_groups, "rows": records}


def write_benchmark_report(output: Path, rows: Iterable[Mapping[str, Any]], *, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    report = benchmark_report(rows, metadata=metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    records = report["rows"]
    fields = sorted({key for row in records for key in row}) if records else ["model_id"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(records)
    md_path = output.with_suffix(".md")
    lines = ["# Magnetic Direction Response Benchmark", "", f"Protocol: `{report['protocol_id']}`", "", "| Model | Experiment | Run type | Validation MAE | Taylor | Derivative | Interpolation | Pareto |", "|---|---|---|---:|---:|---:|---:|---|"]
    pareto_ids = {id(row) for group in report["groups"] for row in group["pareto"]}
    for row in records:
        lines.append("| {model_id} | {experiment_id} | {run_type} | {val_mae} | {taylor_residual} | {derivative_consistency} | {interpolation_error} | {pareto} |".format(pareto="yes" if id(row) in pareto_ids else "no", **{key: row.get(key, "") for key in ("model_id", "experiment_id", "run_type", "val_mae", "taylor_residual", "derivative_consistency", "interpolation_error")}))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def smoke() -> None:
    x = np.linspace(-1.0, 1.0, 9)
    cubic = (x**3 + 2 * x)[:, None]
    center = np.asarray([0.0])
    score = taylor_residual(center, cubic[[0, 1, 2, 6, 7, 8]], x[[0, 1, 2, 6, 7, 8]])
    if score > 1e-10:
        raise AssertionError(f"cubic Taylor smoke failed: {score}")
    theta = np.deg2rad(np.arange(72) * 5.0)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    spectral = fourier_metrics(circle)
    if spectral["high_frequency_energy_fraction"] > 1e-10:
        raise AssertionError("pure first harmonic was classified as high frequency")
    geometry = geometry_metrics(circle)
    if geometry["curvature_residual"] > 0.05:
        raise AssertionError("smooth circle curvature was classified as irregular")
    print(json.dumps({"taylor": score, "spectral": spectral, "geometry": geometry}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "protocol", "report"))
    parser.add_argument("--reference", nargs=3, type=float, default=None)
    parser.add_argument("--structure-id", default="structure")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke()
    elif args.command == "protocol":
        if args.reference is None or args.output is None:
            parser.error("protocol requires --reference x y z and --output")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(direction_protocol(np.asarray(args.reference), args.structure_id), indent=2) + "\n", encoding="utf-8")
        print(args.output)
    else:
        if args.input is None or args.output is None:
            parser.error("report requires --input and --output")
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        write_benchmark_report(args.output, payload.get("rows", payload), metadata=payload.get("metadata", {}))
        print(args.output)


if __name__ == "__main__":
    main()
