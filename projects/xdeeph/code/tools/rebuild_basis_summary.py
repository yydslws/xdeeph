#!/usr/bin/env python3
"""Rebuild the formal 24-point basis-size comparison from per-run CSVs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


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


def plot_metric(rows, metric, ylabel, filename):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    for ax, (family, stage) in zip(axes.flat, [("gaussian", "short"), ("gaussian", "long"), ("bessel", "short"), ("bessel", "long")]):
        for material in MATERIALS:
            selected = sorted([r for r in rows if r["material"] == material and r["stage"] == stage and r["basis_family"] == family], key=lambda r: r["absolute_basis_num"])
            ax.plot([r["absolute_basis_num"] for r in selected], [r[metric] for r in selected], marker=MARKERS[stage], color=COLORS[family], label=material)
        ax.set_title(f"{family.title()} / {stage}")
        ax.set_xlabel("absolute basis number")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


def plot_pareto(rows):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (material, stage) in zip(axes.flat, [(m, s) for m in MATERIALS for s, _ in STAGES]):
        selected = [r for r in rows if r["material"] == material and r["stage"] == stage]
        for r in selected:
            if r["status"] != "available": continue
            alpha = 1.0 if r["accuracy_gate_pass"] else .25
            ax.scatter(r["validation_mae"], r["directional_taylor_residual_mean"], color=COLORS[r["basis_family"]], alpha=alpha, marker=MARKERS[stage], s=70)
            ax.annotate(f"{r['basis_family'][0].upper()}{r['absolute_basis_num']}{'*' if r['pareto_status']=='pareto' else ''}", (r["validation_mae"], r["directional_taylor_residual_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_title(f"{material} / {stage}")
        ax.set_xlabel("validation MAE")
        ax.set_ylabel("DTR mean")
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "mae_vs_dtr_pareto.png", dpi=180)
    plt.close(fig)


def plot_arrows(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, material in zip(axes, MATERIALS):
        for family, bases in TARGETS.items():
            for basis in bases:
                short = next(r for r in rows if r["material"] == material and r["stage"] == "short" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                long = next(r for r in rows if r["material"] == material and r["stage"] == "long" and r["basis_family"] == family and r["absolute_basis_num"] == basis)
                ax.annotate("", xy=(long["validation_mae"], long["directional_taylor_residual_mean"]), xytext=(short["validation_mae"], short["directional_taylor_residual_mean"]), arrowprops={"arrowstyle": "->", "color": COLORS[family], "alpha": .75})
                ax.text(short["validation_mae"], short["directional_taylor_residual_mean"], f"{family[0].upper()}{basis}", fontsize=8)
        ax.set_title(material)
        ax.set_xlabel("validation MAE")
        ax.set_ylabel("DTR mean")
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "short_to_long_arrows.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [read_one(m, s, f, n) for m in MATERIALS for s, _ in STAGES for f, ns in TARGETS.items() for n in ns]
    pareto(rows)
    write_tables(rows)
    write_markdown(rows)
    plot_metric(rows, "validation_mae", "validation MAE", "mae_vs_basis.png")
    plot_metric(rows, "directional_taylor_residual_mean", "DTR mean", "dtr_vs_basis.png")
    plot_pareto(rows)
    plot_arrows(rows)
    print(json.dumps({"complete": sum(r["status"] == "available" for r in rows), "total": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
