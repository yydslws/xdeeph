"""Cluster bootstrap over structures, preserving both paths in each draw."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .metrics import PROTOCOL_ID


def _settings(samples, seed):
    if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _grid(rows):
    """Validate one complete model/partition grid, without dropping any rows."""
    rows = list(rows)
    if not rows:
        raise ValueError("cannot aggregate an empty collection")
    required = ("model_id", "partition", "structure_id", "path_id")
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key] for key in required):
            raise ValueError("rows require nonempty string model/partition/structure/path identifiers")
        if row.get("protocol_id") != PROTOCOL_ID:
            raise ValueError("all curves must use spec-rough-v1")
        if "K" not in row or "plateau_band" not in row:
            raise ValueError("rows require explicit K and plateau_band from curve_metrics")
        # Validate configuration without depending on the availability of E.
        from .metrics import curve_metrics
        curve_metrics(np.zeros(37), np.zeros(37), K=row["K"], plateau_band=row["plateau_band"])
    if len({(r["model_id"], r["partition"]) for r in rows}) != 1:
        raise ValueError("expected a single model/partition group")
    configs = {(r["K"], tuple(r["plateau_band"])) for r in rows}
    if len(configs) != 1:
        raise ValueError("cannot combine different spectral configurations")
    indexed = {(r["structure_id"], r["path_id"]): r for r in rows}
    structures = sorted({r["structure_id"] for r in rows})
    paths = sorted({r["path_id"] for r in rows})
    if len(indexed) != len(rows) or len(structures) != 4 or len(paths) != 2 or len(rows) != 8:
        raise ValueError("formal aggregation requires four structures x two paths, without duplicates")
    if set(indexed) != {(s, p) for s in structures for p in paths}:
        raise ValueError("paths must align across all four structures")
    ordered = [indexed[s, p] for s in structures for p in paths]
    return ordered, structures, paths


def _values(rows):
    """Return complete arrays or an unavailability reason, never partial data."""
    for row in rows:
        if row.get("status") != "available":
            return None, row.get("reason") or "unavailable_curve"
        for key in ("E", "rho_candidate"):
            value = row.get(key)
            if value is None:
                return None, f"missing_{key}"
            if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isreal(value) or not np.isfinite(value):
                raise ValueError(f"{key} must be a finite real scalar")
        if row["E"] < 0 or not 0 <= row["rho_candidate"] <= 1:
            raise ValueError("E must be nonnegative and rho_candidate must lie in [0, 1]")
    return {key: np.asarray([r[key] for r in rows], dtype=float).reshape(4, 2)
            for key in ("E", "rho_candidate")}, None


def _draws(samples, seed):
    return np.random.default_rng(seed).integers(0, 4, size=(samples, 4))


def _bootstrap(values, draws):
    return np.median(values[draws].reshape(len(draws), 8), axis=1)


def _interval(values):
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def _aggregate(rows, structures, paths, draws, seed):
    first = rows[0]
    result = {
        "protocol_id": PROTOCOL_ID, "model_id": first["model_id"], "partition": first["partition"],
        "K": first["K"], "plateau_band": tuple(first["plateau_band"]),
        "structure_ids": structures, "path_ids": paths, "curve_count": 8,
        "bootstrap_samples": len(draws), "bootstrap_seed": int(seed),
        "status": "available", "reason": None, "detected": False,
        "E": None, "E_ci": None, "rho_candidate": None, "rho_candidate_ci": None,
        "rho": None, "rho_ci": None, "rho_status": "unavailable",
    }
    values, reason = _values(rows)
    if values is None:
        result.update(status="unavailable", reason=reason)
        return result
    for key, array in values.items():
        result[key] = float(np.median(array))
        result[key + "_ci"] = _interval(_bootstrap(array, draws))
    result["detected"] = result["E_ci"][0] > 1.0
    if result["detected"]:
        result.update(rho=result["rho_candidate"], rho_ci=result["rho_candidate_ci"], rho_status="detected")
    else:
        result["rho_status"] = "below_detection_limit"
    return result


def aggregate_curves(rows, *, samples=10000, seed=42):
    """Return one summary per model/partition; rows merge labels with curve_metrics.

    Invalid/missing grids raise ValueError. Complete grids with an unavailable
    curve return an unavailable summary, with no median over a reduced subset.
    """
    _settings(samples, seed)
    grouped = defaultdict(list)
    for row in rows:
        try:
            grouped[row["model_id"], row["partition"]].append(row)
        except (KeyError, TypeError) as exc:
            raise ValueError("rows require model_id and partition") from exc
    if not grouped:
        raise ValueError("cannot aggregate an empty collection")
    draws = _draws(samples, seed)
    result = []
    for group in grouped.values():
        ordered, structures, paths = _grid(group)
        result.append(_aggregate(ordered, structures, paths, draws, seed))
    return result


def paired_compare(first, second, *, samples=10000, seed=42):
    """Compare one model/partition grid to another; differences are first-second.

    rho differences remain internal candidates until both E intervals pass the
    detection gate. The two models must already belong to the same scientific
    material/stage/budget comparison group; callers validate that metadata.
    """
    _settings(samples, seed)
    a, structures_a, paths_a = _grid(first)
    b, structures_b, paths_b = _grid(second)
    if structures_a != structures_b or paths_a != paths_b:
        raise ValueError("paired models must have identical structure/path identifiers")
    if (a[0]["partition"], a[0]["K"], tuple(a[0]["plateau_band"])) != (b[0]["partition"], b[0]["K"], tuple(b[0]["plateau_band"])):
        raise ValueError("paired models must share partition, K and plateau_band")
    draws = _draws(samples, seed)
    summary_a = _aggregate(a, structures_a, paths_a, draws, seed)
    summary_b = _aggregate(b, structures_b, paths_b, draws, seed)
    result = {
        "protocol_id": PROTOCOL_ID, "model_a": a[0]["model_id"], "model_b": b[0]["model_id"],
        "partition": a[0]["partition"], "K": a[0]["K"], "plateau_band": tuple(a[0]["plateau_band"]),
        "difference_direction": "first_minus_second", "bootstrap_samples": samples, "bootstrap_seed": seed,
        "status": "available", "reason": None, "E_difference": None, "E_difference_ci": None,
        "E_significant": None, "rho_candidate_difference": None, "rho_candidate_difference_ci": None,
        "rho_difference": None, "rho_difference_ci": None, "rho_significant": None,
        "rho_status": "unavailable", "summary_a": summary_a, "summary_b": summary_b,
    }
    va, ra = _values(a)
    vb, rb = _values(b)
    if va is None or vb is None:
        result.update(status="unavailable", reason=ra or rb)
        return result
    for key in ("E", "rho_candidate"):
        distribution = _bootstrap(va[key], draws) - _bootstrap(vb[key], draws)
        result[key + "_difference"] = float(np.median(va[key]) - np.median(vb[key]))
        result[key + "_difference_ci"] = _interval(distribution)
    lo, hi = result["E_difference_ci"]
    result["E_significant"] = lo > 0 or hi < 0
    if summary_a["detected"] and summary_b["detected"]:
        result["rho_difference"] = result["rho_candidate_difference"]
        result["rho_difference_ci"] = result["rho_candidate_difference_ci"]
        lo, hi = result["rho_difference_ci"]
        result.update(rho_significant=lo > 0 or hi < 0, rho_status="detected")
    else:
        result["rho_status"] = "below_detection_limit"
    return result
