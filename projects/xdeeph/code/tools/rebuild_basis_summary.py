#!/usr/bin/env python3
"""Offline closeout of the fixed 24-point comparison; never submits jobs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import tomllib
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/summaries/basis-size-comparison"
MATERIALS = ("CrI3", "NiBr2")
STAGES = {"short": 44_000, "long": 202_000}
TARGETS = {"gaussian": (96, 128, 160), "bessel": (12, 16, 20)}
COLORS = {"gaussian": "#0072B2", "bessel": "#D55E00"}
GENERATED_AT = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value >= 0 else None
    except (TypeError, ValueError):
        return None


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def label(row):
    return f"{row['basis_type'][0].upper()}{row['absolute_basis_num']}"


def collect(material, stage, family, absolute):
    name = (
        "retrain-20261002-basis-gaussian-default128"
        if family == "gaussian" and absolute == 128
        else f"capacity-scan-{family}-n{absolute}"
    ) + ("-long" if stage == "long" else "")
    path = ROOT / "results" / material / "se-taylor-v1" / name / "results.csv"
    encoded = 0 if family == "gaussian" and absolute == 128 else absolute
    row = dict(material=material, stage=stage, budget=STAGES[stage], basis_type=family,
               basis_num=encoded, absolute_basis_num=absolute, run_id=name,
               training_status="unavailable", status="unavailable", dtr_status="unavailable",
               metric_version="", validation_mae=None, directional_taylor_residual_mean=None,
               result_path=str(path), complete=False)
    errors = []
    raw_rows = read_csv(path)
    raw = raw_rows[0] if len(raw_rows) == 1 else {}
    if not raw:
        errors.append("missing results.csv or expected exactly one result row")
    row.update(status=raw.get("status", "unavailable"),
               dtr_status=raw.get("status", "unavailable"),
               metric_version=raw.get("metric_version", ""),
               validation_mae=number(raw.get("val_mae")),
               directional_taylor_residual_mean=number(raw.get("se_tangent")),
               result_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "")
    if raw.get("model_id") != name:
        errors.append("model_id does not match current run_id")
    if raw.get("basis_type") != family or number(raw.get("basis_num")) != encoded:
        errors.append("result basis does not match target")
    if number(raw.get("budget")) != STAGES[stage]:
        errors.append("result budget does not match stage")
    if row["status"] != "done" or row["metric_version"] != "se-taylor-v1":
        errors.append("DTR not done or metric is not se-taylor-v1")
    if row["validation_mae"] is None or row["directional_taylor_residual_mean"] is None:
        errors.append("finite validation MAE or DTR missing")

    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest.get("material") != material or manifest.get("metric_version") != "se-taylor-v1":
        errors.append("manifest material/metric mismatch")
    expected = {(str(s["structure_id"]), d) for s in manifest.get("structures", [])
                for d in ("tangent_1", "tangent_2")}
    details = [r for r in read_csv(path.parent / "metrics-detail.csv")
               if r.get("model_id") == name and r.get("partition") == "full_canonical"
               and r.get("direction") in ("tangent_1", "tangent_2")]
    actual = {(r["structure_id"], r["direction"]) for r in details}
    row["directional_residual_count"] = len(details)
    values = [number(r.get("se")) for r in details]
    row["dtr_mean_recomputed"] = mean(values) if values and all(v is not None for v in values) else None
    row["dtr_mean_verified"] = (
        len(expected) == len(details) == 8 and expected == actual
        and row["dtr_mean_recomputed"] is not None
        and row["directional_taylor_residual_mean"] is not None
        and math.isclose(row["dtr_mean_recomputed"], row["directional_taylor_residual_mean"],
                         rel_tol=1e-9, abs_tol=1e-12)
    )
    if not row["dtr_mean_verified"]:
        errors.append("4 structures x 2 directions or arithmetic mean verification failed")
    row["manifest_path"] = str(manifest_path)

    # Inspect only the two known locations of this exact run, not historical sweeps.
    run_dirs = [ROOT / "runs" / material / name, ROOT / "runs" / material / "runs-v3" / name]
    configs = [d / "config.toml" for d in run_dirs if (d / "config.toml").is_file()]
    if len(configs) != 1:
        errors.append("training config missing or ambiguous")
    else:
        config = tomllib.loads(configs[0].read_text())
        row["training_config_path"] = str(configs[0])
        advanced = config["model"]["advanced"]
        train = config["process"]["train"]
        if (advanced["basis_type"] != family or advanced["basis_num"] != encoded
                or train["scheduler"]["wcd_decay_steps"] != STAGES[stage]
                or config["data"]["graph"]["dataset_name"] != f"{material}-mag"):
            errors.append("training config basis/budget/material mismatch")
        logs = sorted(configs[0].parent.glob("outputs/*/deepx.log"))
        log = logs[-1] if logs else None
        text = log.read_text(errors="replace") if log else ""
        row["training_log_path"] = str(log) if log else ""
        ended = bool(re.search(r"\[test\] Use-Best-Epoch .*Test-Loss", text))
        row["training_status"] = "completed" if ended else "incomplete"
        maes = [float(v) for v in re.findall(r"Val-Loss ([0-9.eE+-]+)", text)]
        row["training_mae_verified"] = bool(
            maes and row["validation_mae"] is not None
            and math.isclose(min(maes), row["validation_mae"], rel_tol=1e-9, abs_tol=1e-12)
        )
        if not ended:
            errors.append("training completion evidence missing")
        if not row["training_mae_verified"]:
            errors.append("per-run MAE does not match best logged validation MAE")
    row["complete"] = not errors
    row["missing_reason"] = "; ".join(errors)
    return row


def compute_gate_pareto(rows):
    groups = []
    for material in MATERIALS:
        for stage, budget in STAGES.items():
            group = [r for r in rows if (r["material"], r["stage"], r["budget"]) == (material, stage, budget)]
            comparable = [r for r in group if r["training_status"] == "completed"
                          and r["validation_mae"] is not None and r.get("training_mae_verified")]
            best = min((r["validation_mae"] for r in comparable), default=None)
            threshold = 1.2 * best if best is not None else None
            for r in group:
                r["best_comparable_mae"] = best
                r["gate_threshold"] = threshold
                r["accuracy_gate_pass"] = r in comparable and threshold is not None and r["validation_mae"] <= threshold
                r["pareto_status"] = ("metric_unavailable" if not r["complete"] else
                                      "dominated" if r["accuracy_gate_pass"] else "gate_failed")
            eligible = [r for r in group if r["complete"] and r["accuracy_gate_pass"]]
            for r in eligible:
                dominated = any(
                    o is not r and o["validation_mae"] <= r["validation_mae"]
                    and o["directional_taylor_residual_mean"] <= r["directional_taylor_residual_mean"]
                    and (o["validation_mae"] < r["validation_mae"]
                         or o["directional_taylor_residual_mean"] < r["directional_taylor_residual_mean"])
                    for o in eligible
                )
                if not dominated:
                    r["pareto_status"] = "pareto"
            groups.append(dict(material=material, stage=stage, budget=budget, best_mae=best,
                               gate_threshold=threshold,
                               best_mae_candidates=[label(r) for r in comparable if r["validation_mae"] == best],
                               pareto_candidates=[label(r) for r in group if r["pareto_status"] == "pareto"]))
    return groups


def shape(values):
    if any(v is None for v in values):
        return "unavailable"
    if all(a == b for a, b in zip(values, values[1:])):
        return "constant"
    if all(a <= b for a, b in zip(values, values[1:])):
        return "monotonic increasing"
    if all(a >= b for a, b in zip(values, values[1:])):
        return "monotonic decreasing"
    return "U-shape / reversal" if values[1] < values[0] else "inverted-U / reversal"


def analyses(rows):
    curves, pairs = [], []
    for material in MATERIALS:
        for stage in STAGES:
            for family in TARGETS:
                subset = [r for r in rows if r["material"] == material and r["stage"] == stage and r["basis_type"] == family]
                available = all(r["complete"] for r in subset)
                curves.append(dict(material=material, stage=stage, budget=STAGES[stage], basis_type=family,
                                   basis_sequence=" -> ".join(str(r["absolute_basis_num"]) for r in subset),
                                   mae_trend=shape([r["validation_mae"] if r["complete"] else None for r in subset]),
                                   dtr_trend=shape([r["directional_taylor_residual_mean"] if r["complete"] else None for r in subset]),
                                   best_mae_basis=min(subset, key=lambda r: r["validation_mae"])["absolute_basis_num"] if available else None,
                                   best_dtr_basis=min(subset, key=lambda r: r["directional_taylor_residual_mean"])["absolute_basis_num"] if available else None))
        for family, sizes in TARGETS.items():
            for size in sizes:
                short, long = [next(r for r in rows if (r["material"], r["stage"], r["basis_type"], r["absolute_basis_num"])
                                    == (material, stage, family, size)) for stage in STAGES]
                pair = dict(material=material, basis_type=family, absolute_basis_num=size,
                            short_run_id=short["run_id"], long_run_id=long["run_id"],
                            short_budget=STAGES["short"], long_budget=STAGES["long"],
                            complete=short["complete"] and long["complete"])
                for key, source in (("mae", "validation_mae"), ("dtr", "directional_taylor_residual_mean")):
                    a, b = short[source], long[source]
                    pair[f"short_{key}"], pair[f"long_{key}"] = a, b
                    pair[f"delta_{key}"] = b - a if pair["complete"] else None
                    pair[f"relative_delta_{key}"] = (b - a) / a if pair["complete"] and a else None
                pair["outcome"] = ("unavailable" if not pair["complete"] else
                                   "both improve" if pair["delta_mae"] < 0 and pair["delta_dtr"] < 0 else
                                   "MAE improves, DTR worsens" if pair["delta_mae"] < 0 and pair["delta_dtr"] > 0 else
                                   "other")
                pairs.append(pair)
    return curves, pairs


def f(value):
    return "NA" if value is None else f"{value:.10g}"


def pct(value):
    return "NA" if value is None else f"{value:+.3%}"


def write_summaries(rows, groups, curves, pairs):
    metadata = dict(generated_at=GENERATED_AT, protocol_id="se-taylor-v1",
                    ranking_scope="material + stage + budget; six fixed current candidates per group",
                    dtr_definition="arithmetic mean of 4 structures x 2 fixed-|m| tangent residuals",
                    mae_gate_factor=1.20,
                    basis_num_note="Gaussian 128: DeepH basis_num=0, scientific absolute_basis_num=128")
    for material in MATERIALS:
        current = [r for r in rows if r["material"] == material]
        gs = [g for g in groups if g["material"] == material]
        ts = [t for t in curves if t["material"] == material]
        ps = [p for p in pairs if p["material"] == material]
        write_csv(OUT / f"{material}.csv", current)
        write_json(OUT / f"{material}.json", dict(metadata, material=material,
                   complete=sum(r["complete"] for r in current), total=len(current),
                   rows=current, groups=gs, within_family_trends=ts, short_to_long=ps))
        lines = [f"# {material} Basis Size Comparison", "",
                 f"Snapshot: {GENERATED_AT}. {sum(r['complete'] for r in current)}/12 complete.",
                 "Source: formal per-run results only; status=done, metric=se-taylor-v1.",
                 "Training config/log and 8 directional residuals verified. Gaussian 128 is encoded as basis_num=0.",
                 "Gate is MAE <= 1.20 * group best; groups are material x stage x budget.",
                 "Lower validation MAE and lower fixed-|m| DTR mean are preferred.", "",
                 "| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate pass | Pareto status | Run |",
                 "|---|---|---:|---:|---:|---|---|---|"]
        lines += [f"| {r['stage']} | {r['basis_type']} | {r['absolute_basis_num']} | {f(r['validation_mae'])} | {f(r['directional_taylor_residual_mean'])} | {r['accuracy_gate_pass']} | {r['pareto_status']} | `{r['run_id']}` |" for r in current]
        lines += ["", "## Gate And Pareto", "",
                  "| Stage | Budget | Best MAE | Threshold | Pareto |", "|---|---:|---:|---:|---|"]
        lines += [f"| {g['stage']} | {g['budget']} | {f(g['best_mae'])} | {f(g['gate_threshold'])} | {', '.join(g['pareto_candidates'])} |" for g in gs]
        lines += ["", "## Within-Family Trends", "",
                  "| Stage | Family | Basis sequence | MAE trend | DTR trend | Best MAE basis | Best DTR basis |",
                  "|---|---|---|---|---|---:|---:|"]
        lines += [f"| {t['stage']} | {t['basis_type']} | {t['basis_sequence']} | {t['mae_trend']} | {t['dtr_trend']} | {t['best_mae_basis']} | {t['best_dtr_basis']} |" for t in ts]
        lines += ["", "## Short To Long", "",
                  "Delta = long - short; relative delta = delta / short.", "",
                  "| Family | Basis | Delta MAE | Relative delta MAE | Delta DTR | Relative delta DTR | Outcome |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        lines += [f"| {p['basis_type']} | {p['absolute_basis_num']} | {f(p['delta_mae'])} | {pct(p['relative_delta_mae'])} | {f(p['delta_dtr'])} | {pct(p['relative_delta_dtr'])} | {p['outcome']} |" for p in ps]
        missing = [r for r in current if not r["complete"]]
        lines += ["", "## Completeness", "", "All 12 positions complete." if not missing else "\n".join(f"- {r['run_id']}: {r['missing_reason']}" for r in missing)]
        lines += ["", "Figures: ../basis-size-comparison/{mae_vs_basis,dtr_vs_basis,mae_vs_dtr_pareto,short_to_long_arrows}.{png,svg,pdf}.",
                  "Historical figure directories are retained and excluded from this current matrix."]
        (OUT / f"{material}.md").write_text("\n".join(lines) + "\n")
    write_csv(OUT / "integrity.csv", rows)
    write_json(OUT / "integrity.json", dict(metadata, complete=sum(r["complete"] for r in rows),
                                         total=len(rows), missing=[r for r in rows if not r["complete"]], rows=rows))
    write_csv(OUT / "within_family_trends.csv", curves)
    write_json(OUT / "within_family_trends.json", curves)
    write_csv(OUT / "short_to_long.csv", pairs)
    write_json(OUT / "short_to_long.json", pairs)


def save_figure(fig, stem):
    files = []
    for suffix in (".png", ".svg", ".pdf"):
        path = OUT / (stem + suffix)
        fig.savefig(path, dpi=220, facecolor="white")
        files.append(str(path))
    plt.close(fig)
    return files


def style_axes(ax):
    ax.grid(alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))


def metric_figures(rows, field, title, stem):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i, material in enumerate(MATERIALS):
        for j, family in enumerate(TARGETS):
            ax = axes[i, j]
            for stage in STAGES:
                subset = [r for r in rows if r["material"] == material and r["basis_type"] == family and r["stage"] == stage and r["complete"]]
                ax.plot([r["absolute_basis_num"] for r in subset], [r[field] for r in subset],
                        marker="o" if stage == "short" else "s", linestyle="--" if stage == "short" else "-",
                        color="#0072B2" if stage == "short" else "#D55E00",
                        label=f"{stage} ({STAGES[stage]:,})", linewidth=1.8)
            ax.set(title=f"{material} / {family.title()}", xlabel="Absolute basis number", ylabel=title,
                   xticks=TARGETS[family])
            style_axes(ax)
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(title + " vs basis size", fontsize=14)
    return save_figure(fig, stem)


def pareto_figures(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, (material, stage) in zip(axes.flat, [(m, s) for m in MATERIALS for s in STAGES]):
        subset = [r for r in rows if r["material"] == material and r["stage"] == stage and r["complete"]]
        frontier = sorted([r for r in subset if r["pareto_status"] == "pareto"], key=lambda r: r["validation_mae"])
        ax.plot([r["validation_mae"] for r in frontier], [r["directional_taylor_residual_mean"] for r in frontier],
                color="#333", linestyle="--", linewidth=1, zorder=1)
        for r in subset:
            status = r["pareto_status"]
            x, y = r["validation_mae"], r["directional_taylor_residual_mean"]
            ax.scatter(x, y, color=COLORS[r["basis_type"]], marker="o" if r["basis_type"] == "gaussian" else "s",
                       alpha=.3 if status == "gate_failed" else 1, s=65,
                       edgecolor="black" if status == "pareto" else "none", linewidth=1.4, zorder=3)
            # Keep near-coincident labels on separate sides.
            offsets = {"G96": (-6, 12), "G128": (7, 7), "G160": (-7, -17),
                       "B12": (7, 7), "B16": (6, -15), "B20": (7, 8)}
            dx, dy = offsets[label(r)]
            ax.annotate(label(r) + (" *" if status == "pareto" else ""), (x, y), xytext=(dx, dy),
                        textcoords="offset points", ha="right" if dx < 0 else "left", fontsize=9,
                        color="#888" if status == "gate_failed" else "#222")
        ax.set(title=f"{material} / {stage} ({STAGES[stage]:,})", xlabel="Validation MAE", ylabel="DTR mean")
        ax.margins(x=.18, y=.15)
        style_axes(ax)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    fig.suptitle("MAE-DTR Pareto: * = frontier; faded = gate failed", fontsize=13)
    return save_figure(fig, "mae_vs_dtr_pareto")


def arrow_figures(rows, pairs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, material in zip(axes, MATERIALS):
        for p in pairs:
            if p["material"] != material or not p["complete"]:
                continue
            color = COLORS[p["basis_type"]]
            ax.annotate("", xy=(p["long_mae"], p["long_dtr"]), xytext=(p["short_mae"], p["short_dtr"]),
                        arrowprops=dict(arrowstyle="-|>", color=color, alpha=.75, lw=1.4), zorder=1)
            ax.scatter(p["short_mae"], p["short_dtr"], facecolor="white", edgecolor=color, s=45, marker="o", zorder=3)
            ax.scatter(p["long_mae"], p["long_dtr"], color=color, s=40, marker="s", zorder=3)
            text = f"{p['basis_type'][0].upper()}{p['absolute_basis_num']}"
            dx, dy = {"G96": (-7, 9), "G128": (-8, -14), "G160": (7, 7),
                      "B12": (7, 7), "B16": (6, 9), "B20": (7, -14)}[text]
            ax.annotate(text, (p["short_mae"], p["short_dtr"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=9, ha="right" if dx < 0 else "left")
        ax.set(title=material, xlabel="Validation MAE", ylabel="DTR mean")
        ax.margins(x=.15, y=.12)
        style_axes(ax)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    handles = [Line2D([], [], color=color, label=family.title()) for family, color in COLORS.items()]
    handles += [Line2D([], [], marker="o", markerfacecolor="white", color="#444", linestyle="none", label="short"),
                Line2D([], [], marker="s", color="#444", linestyle="none", label="long")]
    axes[0].legend(handles=handles, fontsize=8, frameon=False)
    fig.suptitle("Short (44,000) to long (202,000): fixed-|m| directional DTR", fontsize=13)
    return save_figure(fig, "short_to_long_arrows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [collect(m, s, fam, size) for m in MATERIALS for s in STAGES
            for fam, sizes in TARGETS.items() for size in sizes]
    groups = compute_gate_pareto(rows)
    curves, pairs = analyses(rows)
    write_summaries(rows, groups, curves, pairs)
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    files = metric_figures(rows, "validation_mae", "Validation MAE", "mae_vs_basis")
    files += metric_figures(rows, "directional_taylor_residual_mean", "DTR mean", "dtr_vs_basis")
    files += pareto_figures(rows)
    files += arrow_figures(rows, pairs)
    write_json(OUT / "figure-manifest.json", dict(generated_at=GENERATED_AT, protocol="se-taylor-v1",
               source_tables=["CrI3.csv", "NiBr2.csv", "short_to_long.csv"], figures=files,
               historical_figures="Existing material subdirectories are historical, excluded from current ranking."))
    print(json.dumps(dict(complete=sum(r["complete"] for r in rows), total=len(rows),
                          groups=groups, missing=[dict(run_id=r["run_id"], reason=r["missing_reason"])
                                                 for r in rows if not r["complete"]]), indent=2))


if __name__ == "__main__":
    main()
