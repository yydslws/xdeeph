"""Read the existing se-taylor-v1 protocol without redefining its metric."""

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import csv
import json
import math
from pathlib import Path
from statistics import mean, median

FORMAL_PROTOCOL = "se-taylor-v1"


def finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def statistics(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    position = (len(ordered) - 1) * 0.9
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return {
        "mean": mean(ordered),
        "median": median(ordered),
        "p90": ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower),
        "worst": ordered[-1],
    }


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def formal_summary(root: Path, model: str):
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("metric_version") != FORMAL_PROTOCOL:
        return {}
    result = next(
        (
            row
            for row in csv_rows(root / "results.csv")
            if row.get("model_id") == model and row.get("status") == "done"
        ),
        None,
    )
    if result is None or finite(result.get("se_tangent")) is None:
        return {}
    details = [
        row
        for row in csv_rows(root / "metrics-detail.csv")
        if row.get("model_id") == model
        and row.get("partition") == "full_canonical"
        and row.get("direction") in {"tangent_1", "tangent_2"}
        and finite(row.get("se")) is not None
    ]
    expected = {
        (str(item["structure_id"]), direction)
        for item in manifest.get("structures", [])
        for direction in ("tangent_1", "tangent_2")
    }
    actual = {(row["structure_id"], row["direction"]) for row in details}
    if expected and (actual != expected or len(details) != len(expected)):
        return {}
    summary = statistics([finite(row["se"]) for row in details])
    if summary:
        worst = max(details, key=lambda row: finite(row["se"]))
        summary["worst_structure"] = worst["structure_id"]
    # Preserve the scorer's arithmetic mean even if only the legacy aggregate exists.
    summary["mean"] = finite(result["se_tangent"])
    summary["protocol_id"] = FORMAL_PROTOCOL
    summary["result_path"] = str(root / "results.csv")
    summary["details_path"] = str(root / "metrics-detail.csv") if details else ""
    return summary
