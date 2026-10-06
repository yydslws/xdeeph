#!/usr/bin/env python3
"""Rebuild the formal 24-point basis-size comparison from per-run CSVs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path



ROOT = Path("/share/lws/projects/xdeeph")
OUT = ROOT / "results/summaries/basis-size-comparison"
MATERIALS = ("CrI3", "NiBr2")
STAGES = (("short", 44_000), ("long", 202_000))
TARGETS = {
    "gaussian": (96, 128, 160),
    "bessel": (12, 16, 20),
}
COLORS = {"gaussian": "#1769aa", "bessel": "#c44e52"}
MARKERS = {"short": "o", "long": "s"}


def run_path(material: str, stage: str, family: str, absolute: int) -> Path:
    if absolute == 128 and family == "gaussian":
        name = "retrain-20261002-basis-gaussian-default128"
        if stage == "long":
            name += "-long"
    else:
        name = f"capacity-scan-{family}-n{absolute}"
        if stage == "long":
            name += "-long"
    return ROOT / "results" / material / "se-taylor-v1" / name / "results.csv"


def read_one(material: str, stage: str, family: str, absolute: int) -> dict:
    path = run_path(material, stage, family, absolute)
    row = {
        "material": material,
        "stage": stage,
        "budget": dict(STAGES)[stage],
        "basis_family": family,
        "basis_num": 0 if absolute == 128 and family == "gaussian" else absolute,
        "absolute_basis_num": absolute,
        "run_id": path.parent.name,
        "result_path": str(path),
        "training_status": "missing",
        "metric_version": "",
        "validation_mae": None,
        "directional_taylor_residual_mean": None,
        "status": "metric_unavailable",
    }
    if not path.exists():
        row["missing_reason"] = "results.csv missing"
        return row
    with path.open(newline="") as handle:
        raw = next(csv.DictReader(handle))
    row["training_status"] = raw.get("status", "")
    row["metric_version"] = raw.get("metric_version", "")
    row["validation_mae"] = float(raw["val_mae"]) if raw.get("val_mae") else None
    # se_tangent is the formal arithmetic mean over the eight fixed-|m| points.
    row["directional_taylor_residual_mean"] = (
        float(raw["se_tangent"]) if raw.get("se_tangent") else None
    )
    if row["training_status"] != "done":
        row["missing_reason"] = f"status={row['training_status']}"
    elif row["metric_version"] != "se-taylor-v1":
        row["missing_reason"] = f"metric_version={row['metric_version']}"
    elif row["validation_mae"] is None or row["directional_taylor_residual_mean"] is None:
        row["missing_reason"] = "MAE or DTR missing"
    else:
        row["status"] = "available"
    return row


def pareto(rows: list[dict]) -> None:
    for material in MATERIALS:
        for stage, _ in STAGES:
            group = [r for r in rows if r["material"] == material and r["stage"] == stage]
            valid = [r for r in group if r["status"] == "available"]
            best = min((r["validation_mae"] for r in valid), default=None)
            threshold = 1.2 * best if best is not None else None
            for r in group:
                r["best_comparable_mae"] = best
                r["gate_threshold"] = threshold
                r["accuracy_gate_pass"] = (
                    r["status"] == "available" and threshold is not None and r["validation_mae"] <= threshold
                )
                r["pareto_status"] = "metric_unavailable" if r["status"] != "available" else (
                    "gate_failed" if not r["accuracy_gate_pass"] else "dominated"
                )
            eligible = [r for r in group if r["accuracy_gate_pass"]]
            for r in eligible:
                dominated = any(
                    other is not r
                    and other["validation_mae"] <= r["validation_mae"]
                    and other["directional_taylor_residual_mean"] <= r["directional_taylor_residual_mean"]
                    and (
                        other["validation_mae"] < r["validation_mae"]
                        or other["directional_taylor_residual_mean"] < r["directional_taylor_residual_mean"]
                    )
                    for other in eligible
                )
                if not dominated:
                    r["pareto_status"] = "pareto"


def jsonable(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        item = dict(row)
        for key, value in item.items():
            if isinstance(value, float) and not math.isfinite(value):
                item[key] = None
        out.append(item)
    return out


def write_tables(rows: list[dict]) -> None:
    fields = [
        "material", "stage", "budget", "basis_family", "basis_num", "absolute_basis_num", "run_id",
        "training_status", "metric_version", "validation_mae", "directional_taylor_residual_mean",
        "best_comparable_mae", "gate_threshold", "accuracy_gate_pass", "pareto_status", "status",
        "missing_reason", "result_path",
    ]
    for material in MATERIALS:
        selected = [r for r in rows if r["material"] == material]
        with (OUT / f"{material}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(selected)
        payload = {
            "generated_at": "2026-10-06",
            "material": material,
            "protocol_id": "se-taylor-v1",
            "basis_num_note": "Gaussian 128 is encoded as basis_num=0; absolute_basis_num=128 is used for science reporting.",
            "comparison_scope": "material + stage + budget; six current candidates per group",
            "mae_gate": "validation_mae <= 1.20 * best comparable validation_mae",
            "dtr_definition": "arithmetic mean over 4 structures x 2 fixed-|m| tangent directions",
            "rows": jsonable(selected),
        }
        (OUT / f"{material}.json").write_text(json.dumps(payload, indent=2) + "\n")


def fmt(value):
    return "NA" if value is None else f"{value:.8g}"


def trend(rows: list[dict], material: str, stage: str, family: str) -> dict:
    selected = sorted(
        [r for r in rows if r["material"] == material and r["stage"] == stage and r["basis_family"] == family],
        key=lambda r: r["absolute_basis_num"],
    )
    mae = [r["validation_mae"] for r in selected]
    dtr = [r["directional_taylor_residual_mean"] for r in selected]
    def direction(values):
        if any(v is None for v in values): return "unavailable"
        if all(values[i] <= values[i + 1] for i in range(len(values) - 1)):
            return "non-decreasing"
        if all(values[i] >= values[i + 1] for i in range(len(values) - 1)):
            return "non-increasing"
        return "non-monotonic"
    return {
        "basis": [r["absolute_basis_num"] for r in selected],
        "mae_direction": direction(mae),
        "dtr_direction": direction(dtr),
        "mae_best": min(selected, key=lambda r: r["validation_mae"])["absolute_basis_num"] if mae else None,
        "dtr_best": min(selected, key=lambda r: r["directional_taylor_residual_mean"])["absolute_basis_num"] if dtr else None,
    }


def write_markdown(rows: list[dict]) -> None:
    for material in MATERIALS:
        selected = [r for r in rows if r["material"] == material]
        lines = [
            f"# {material} Basis Size Comparison",
            "",
            "Formal current matrix from per-run `results.csv` files; only `status=done` and `metric_version=se-taylor-v1` are accepted.",
            "Gaussian 128 is reported as `absolute_basis_num=128` although DeepH stores `basis_num=0`.",
            "",
            "| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate | Pareto | Run |",
            "|---|---|---:|---:|---:|---|---|---|",
        ]
        for r in selected:
            lines.append(f"| {r['stage']} | {r['basis_family']} | {r['absolute_basis_num']} | {fmt(r['validation_mae'])} | {fmt(r['directional_taylor_residual_mean'])} | {r['accuracy_gate_pass']} | {r['pareto_status']} | `{r['run_id']}` |")
        lines += ["", "## Gate thresholds"]
        for stage, budget in STAGES:
            group = [r for r in selected if r["stage"] == stage]
            best = group[0]["best_comparable_mae"]
            lines.append(f"- {stage} ({budget:,} steps): best MAE `{fmt(best)}`, threshold `{fmt(1.2 * best)}`.")
        lines += ["", "## Within-family trends"]
        for stage, _ in STAGES:
            for family in TARGETS:
                t = trend(rows, material, stage, family)
                lines.append(f"- {stage} {family} ({' -> '.join(map(str, t['basis']))}): MAE {t['mae_direction']} (best {t['mae_best']}); DTR {t['dtr_direction']} (best {t['dtr_best']}).")
        lines += ["", "## Short to long paired changes", "", "| Family | Basis | ΔMAE | Relative ΔMAE | ΔDTR | Relative ΔDTR |", "|---|---:|---:|---:|---:|---:|"]
        for family, bases in TARGETS.items():
            for basis in bases:
                short = next(r for r in selected if r["stage"] == "short" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                long = next(r for r in selected if r["stage"] == "long" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                dm = long["validation_mae"] - short["validation_mae"]
                dd = long["directional_taylor_residual_mean"] - short["directional_taylor_residual_mean"]
                lines.append(f"| {family} | {basis} | {dm:.8g} | {dm / short['validation_mae']:.3%} | {dd:.8g} | {dd / short['directional_taylor_residual_mean']:.3%} |")
        (OUT / f"{material}.md").write_text("\n".join(lines) + "\n")


def svg_document(title, body, width=1000, height=700):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/><text x="30" y="35" font-family="sans-serif" font-size="22" font-weight="bold">{title}</text>{body}</svg>\n'''


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plot_metric(rows, metric, ylabel, filename):
    panels = [("gaussian", "short"), ("gaussian", "long"), ("bessel", "short"), ("bessel", "long")]
    body = []
    for index, (family, stage) in enumerate(panels):
        ox, oy, pw, ph = 55 + (index % 2) * 470, 75 + (index // 2) * 285, 390, 210
        selected_all = [r for r in rows if r["stage"] == stage and r["basis_family"] == family and r[metric] is not None]
        values = [r[metric] for r in selected_all]
        xmin, xmax = min(TARGETS[family]), max(TARGETS[family])
        ymin, ymax = min(values) * .95, max(values) * 1.05
        sx = lambda x: ox + 35 + (x - xmin) / (xmax - xmin or 1) * (pw - 50)
        sy = lambda y: oy + ph - 25 - (y - ymin) / (ymax - ymin or 1) * (ph - 45)
        body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/><text x="{ox+8}" y="{oy+20}" font-family="sans-serif" font-size="16">{family.title()} / {stage}</text>')
        body.append(f'<text x="{ox+8}" y="{oy+ph-5}" font-family="sans-serif" font-size="11">basis number</text><text x="{ox+5}" y="{oy+42}" font-family="sans-serif" font-size="11" transform="rotate(-90 {ox+5},{oy+42})">{esc(ylabel)}</text>')
        for material in MATERIALS:
            selected = sorted([r for r in selected_all if r["material"] == material], key=lambda r: r["absolute_basis_num"])
            points = " ".join(f"{sx(r['absolute_basis_num']):.1f},{sy(r[metric]):.1f}" for r in selected)
            body.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[family]}" stroke-width="2" stroke-dasharray="{"" if material=="CrI3" else "6,4"}"/>')
            for r in selected:
                body.append(f'<circle cx="{sx(r["absolute_basis_num"]):.1f}" cy="{sy(r[metric]):.1f}" r="4" fill="{COLORS[family]}"/><text x="{sx(r["absolute_basis_num"])+5:.1f}" y="{sy(r[metric])-5:.1f}" font-family="sans-serif" font-size="10">{material}</text>')
    (OUT / filename).write_text(svg_document(ylabel + " vs absolute basis", "".join(body)))


def plot_pareto(rows):
    body = []
    for index, (material, stage) in enumerate([(m, s) for m in MATERIALS for s, _ in STAGES]):
        ox, oy, pw, ph = 55 + (index % 2) * 470, 75 + (index // 2) * 285, 390, 210
        selected = [r for r in rows if r["material"] == material and r["stage"] == stage]
        valid = [r for r in selected if r["status"] == "available"]
        xmin, xmax = min(r["validation_mae"] for r in valid), max(r["validation_mae"] for r in valid)
        ymin, ymax = min(r["directional_taylor_residual_mean"] for r in valid), max(r["directional_taylor_residual_mean"] for r in valid)
        sx = lambda x: ox + 35 + (x - xmin) / (xmax - xmin or 1) * (pw - 50)
        sy = lambda y: oy + ph - 25 - (y - ymin) / (ymax - ymin or 1) * (ph - 45)
        body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/><text x="{ox+8}" y="{oy+20}" font-family="sans-serif" font-size="16">{material} / {stage}</text>')
        for r in selected:
            if r["status"] != "available": continue
            opacity = 1 if r["accuracy_gate_pass"] else .25
            label = f"{r['basis_family'][0].upper()}{r['absolute_basis_num']}{'*' if r['pareto_status']=='pareto' else ''}"
            body.append(f'<circle cx="{sx(r["validation_mae"]):.1f}" cy="{sy(r["directional_taylor_residual_mean"]):.1f}" r="6" fill="{COLORS[r["basis_family"]]}" opacity="{opacity}"/><text x="{sx(r["validation_mae"])+8:.1f}" y="{sy(r["directional_taylor_residual_mean"])-5:.1f}" font-family="sans-serif" font-size="11">{label}</text>')
    (OUT / "mae_vs_dtr_pareto.svg").write_text(svg_document("MAE vs DTR Pareto (star = Pareto candidate)", "".join(body)))


def plot_arrows(rows):
    body = []
    for index, material in enumerate(MATERIALS):
        ox, oy, pw, ph = 55 + index * 470, 90, 390, 450
        selected = [r for r in rows if r["material"] == material and r["status"] == "available"]
        xmin, xmax = min(r["validation_mae"] for r in selected), max(r["validation_mae"] for r in selected)
        ymin, ymax = min(r["directional_taylor_residual_mean"] for r in selected), max(r["directional_taylor_residual_mean"] for r in selected)
        sx = lambda x: ox + 35 + (x - xmin) / (xmax - xmin or 1) * (pw - 50)
        sy = lambda y: oy + ph - 35 - (y - ymin) / (ymax - ymin or 1) * (ph - 55)
        body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/><text x="{ox+8}" y="{oy+22}" font-family="sans-serif" font-size="18">{material}</text>')
        for family, bases in TARGETS.items():
            for basis in bases:
                short = next(r for r in rows if r["material"] == material and r["stage"] == "short" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                long = next(r for r in rows if r["material"] == material and r["stage"] == "long" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                body.append(f'<defs><marker id="arr{index}{family}{basis}" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="{COLORS[family]}"/></marker></defs><line x1="{sx(short["validation_mae"]):.1f}" y1="{sy(short["directional_taylor_residual_mean"]):.1f}" x2="{sx(long["validation_mae"]):.1f}" y2="{sy(long["directional_taylor_residual_mean"]):.1f}" stroke="{COLORS[family]}" marker-end="url(#arr{index}{family}{basis})"/><text x="{sx(short["validation_mae"])+4:.1f}" y="{sy(short["directional_taylor_residual_mean"])-5:.1f}" font-family="sans-serif" font-size="11">{family[0].upper()}{basis}</text>')
    (OUT / "short_to_long_arrows.svg").write_text(svg_document("Short to long training movement", "".join(body), width=1000, height=600))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [read_one(m, s, f, n) for m in MATERIALS for s, _ in STAGES for f, ns in TARGETS.items() for n in ns]
    pareto(rows)
    write_tables(rows)
    write_markdown(rows)
    plot_metric(rows, "validation_mae", "validation MAE", "mae_vs_basis.svg")
    plot_metric(rows, "directional_taylor_residual_mean", "DTR mean", "dtr_vs_basis.svg")
    plot_pareto(rows)
    plot_arrows(rows)
    print(json.dumps({"complete": sum(r["status"] == "available" for r in rows), "total": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
