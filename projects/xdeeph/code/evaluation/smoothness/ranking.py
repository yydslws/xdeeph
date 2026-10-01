"""Ranking helpers for accuracy-gated smoothness reports."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


from math import inf


MAIN_METRIC = "se_tangent"


def _identifier(row: dict[str, str]) -> str:
    return row.get("model_id") or row.get("run_id") or row.get("label") or ""


def _metric_value(row: dict[str, str]) -> float:
    try:
        return float(row.get(MAIN_METRIC, ""))
    except (TypeError, ValueError):
        return inf


def rank_rows(rows: list[dict[str, str]], eligible_ids: set[str]) -> list[dict[str, str]]:
    """Rank accuracy-eligible rows by tangent SE and preserve the rest."""
    eligible = [row for row in rows if _identifier(row) in eligible_ids and _metric_value(row) < inf]
    remainder = [row for row in rows if row not in eligible]
    eligible.sort(key=lambda row: (_metric_value(row), _identifier(row)))
    return eligible + remainder
