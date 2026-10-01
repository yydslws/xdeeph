#!/usr/bin/env python3
"""Aggregate directional benchmark outputs and create publication-ready figures."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.directional_metric_benchmark import bootstrap_rank_stability, pareto_front, rank_correlation, summary


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    if not rows and fields is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        # Aggregates may carry diagnostic-only fields that are intentionally
        # not part of a public projection.  Keep the CSV schema stable and
        # ignore extra internal columns while preserving missing fields.
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def rank_map(rows: list[dict[str, str]], metric: str, *, partition: str = "full") -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("metric") != metric or row.get("partition") != partition:
            continue
        try:
            values[row["model_id"]].append(float(row["value"]))
        except (KeyError, ValueError):
            continue
    means = {model: float(np.mean(items)) for model, items in values.items() if items}
    ordered = sorted(means, key=lambda model: (means[model], model))
    return {model: float(index + 1) for index, model in enumerate(ordered)}


def aggregate(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    raw: list[dict[str, str]] = []
    noise: list[dict[str, str]] = []
    for model_root in sorted((root / "models").glob("*/")):
        raw.extend(read_rows(model_root / "raw_metric_rows.csv"))
        noise.extend(read_rows(model_root / "noise_robustness.csv"))
    return raw, noise


def model_structure_rows(raw: list[dict[str, str]], metric: str) -> list[dict[str, object]]:
    """Collapse raw rows to one value per model and validation structure."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in raw:
        if row.get("metric") != metric or row.get("partition") != "full":
            continue
        if row.get("normalization") not in {"response", "none"}:
            continue
        try:
            grouped[(row["model_id"], row["structure_id"])].append(float(row["value"]))
        except (KeyError, ValueError):
            continue
    return [{"model_id": model, "structure_id": structure, "metric": metric, "value": float(np.mean(values))}
            for (model, structure), values in sorted(grouped.items()) if values]


def write_response_summary(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model_root in sorted((root / "models").glob("*/")):
        path = model_root / "response_curves.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        curves = payload.get("curves", [])
        grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
        for row in curves:
            grouped[(str(row.get("profile", "")), str(row.get("structure_id", "")), str(row.get("direction_deg", "")), str(row.get("partition", "")))].append(float(row["amplitude"]))
        for (profile, structure, direction, partition), values in sorted(grouped.items()):
            rows.append({"model_id": payload.get("model_id", model_root.name), "profile": profile, "structure_id": structure, "direction_deg": direction, "partition": partition, **summary(values), "sample_count": len(values)})
    write_csv(root / "response_summary.csv", rows, ["model_id", "profile", "structure_id", "direction_deg", "partition", "mean", "median", "p90", "max", "sample_count"])
    return rows


def write_stability_and_pareto(root: Path, raw: list[dict[str, str]], aggregate_rows: list[dict[str, object]]) -> None:
    stability: list[dict[str, object]] = []
    metrics = ["taylor_residual", "derivative_consistency", "local_interpolation_error"]
    for metric in metrics:
        rows = model_structure_rows(raw, metric)
        if len({str(row["model_id"]) for row in rows}) < 2 or len({str(row["structure_id"]) for row in rows}) < 2:
            stability.append({"metric": metric, "status": "unavailable", "reason": "need_at_least_two_models_and_structures"})
            continue
        intervals = bootstrap_rank_stability(rows, metric, samples=1000, seed=42)
        for model, values in intervals.items():
            stability.append({"metric": metric, "model_id": model, "status": "complete", "seed": 42, "bootstrap_samples": 1000, **values})
    write_csv(root / "bootstrap_rank_intervals.csv", stability)

    comparison: list[dict[str, object]] = []
    for metric_a in metrics:
        for metric_b in metrics:
            left = {str(row["model_id"]): float(row["value"]) for row in model_structure_rows(raw, metric_a)}
            right = {str(row["model_id"]): float(row["value"]) for row in model_structure_rows(raw, metric_b)}
            rho, kendall = rank_correlation(left, right)
            comparison.append({"metric_a": metric_a, "metric_b": metric_b, "stratum": "all_structures", "spearman": rho, "kendall": kendall, "model_count": len(set(left) & set(right))})
    write_csv(root / "rank_stability.csv", comparison, ["metric_a", "metric_b", "stratum", "spearman", "kendall", "model_count"])

    pivots: dict[str, dict[str, object]] = {}
    for row in aggregate_rows:
        if row.get("partition") != "full" or row.get("normalization") not in {"response", "none"}:
            continue
        metric = str(row["metric"])
        if metric in metrics:
            pivots.setdefault(str(row["model_id"]), {})[metric] = float(row["median"])
    pareto_rows = []
    for row in pareto_front([{"model_id": model, **values} for model, values in pivots.items()], objectives=tuple(metrics)):
        pareto_rows.append({"model_id": row["model_id"], "pareto": True, **{metric: row.get(metric, "") for metric in metrics}})
    for model, values in pivots.items():
        if not any(row["model_id"] == model for row in pareto_rows):
            pareto_rows.append({"model_id": model, "pareto": False, **{metric: values.get(metric, "") for metric in metrics}})
    write_csv(root / "pareto.csv", pareto_rows, ["model_id", "pareto", *metrics])


def make_figures(root: Path, raw: list[dict[str, str]], aggregate_rows: list[dict[str, object]]) -> list[str]:
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    for model_root in sorted((root / "models").glob("*/")):
        path = model_root / "response_curves.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        curves = [row for row in payload.get("curves", []) if row.get("profile") == "full_rotation" and row.get("partition") in {"full", "onsite", "hopping"}]
        if not curves:
            continue
        fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
        for partition in ("full", "onsite", "hopping"):
            selected = sorted((row for row in curves if row.get("partition") == partition), key=lambda row: float(row["angle_deg"]))
            if selected:
                ax.plot([float(row["angle_deg"]) for row in selected], [float(row["amplitude"]) for row in selected], linewidth=1.2, label=partition)
        ax.set_xlabel("rotation angle (deg)")
        ax.set_ylabel("Frobenius response amplitude")
        ax.set_title(f"{model_root.name} full directional response")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        path = figures / f"response_curve_{model_root.name}.png"
        fig.savefig(path, dpi=250)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))
    full = [row for row in aggregate_rows if row["partition"] == "full"]
    if full:
        models = sorted({str(row["model_id"]) for row in full})
        metrics = sorted({f"{row['metric']}|{row['normalization']}|{row['scale_deg']}" for row in full})
        matrix = np.full((len(metrics), len(models)), np.nan)
        for i, metric in enumerate(metrics):
            for j, model in enumerate(models):
                values = [float(row["median"]) for row in full if row["model_id"] == model and f"{row['metric']}|{row['normalization']}|{row['scale_deg']}" == metric]
                if values:
                    matrix[i, j] = values[0]
        fig, ax = plt.subplots(figsize=(max(6.5, len(models) * 0.9), max(4.0, len(metrics) * 0.22)), constrained_layout=True)
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
        ax.set_xticks(range(len(models)), models, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(metrics)), metrics, fontsize=7)
        ax.set_title("Directional metric × model (full canonical; median)")
        fig.colorbar(image, ax=ax, label="metric value")
        path = figures / "metric_model_heatmap.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    scale_rows = [row for row in full if row["metric"] in {"taylor_residual", "derivative_consistency", "local_interpolation_error"}]
    if scale_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
        for metric in sorted({str(row["metric"]) for row in scale_rows}):
            x = sorted({float(row["scale_deg"]) for row in scale_rows if row["metric"] == metric})
            values = []
            for scale in x:
                subset = [float(row["median"]) for row in scale_rows if row["metric"] == metric and float(row["scale_deg"]) == scale]
                values.append(float(np.mean(subset)) if subset else np.nan)
            ax.plot(x, values, marker="o", linewidth=1.6, label=metric)
        ax.set_xlabel("maximum local angle (deg)")
        ax.set_ylabel("median metric value")
        ax.set_title("Local metric scale response")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        path = figures / "scale_stability.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    metric_maps: dict[str, dict[str, float]] = {}
    for metric in sorted({str(row["metric"]) for row in full}):
        values: dict[str, list[float]] = defaultdict(list)
        for row in full:
            if row["metric"] == metric:
                values[str(row["model_id"])].append(float(row["median"]))
        metric_maps[metric] = {model: float(np.mean(items)) for model, items in values.items()}
    names = sorted(metric_maps)
    if names:
        corr = np.ones((len(names), len(names)))
        for i, left in enumerate(names):
            for j, right in enumerate(names):
                left_values = metric_maps[left]
                right_values = metric_maps[right]
                rho, _ = rank_correlation(left_values, right_values)
                corr[i, j] = rho
        fig, ax = plt.subplots(figsize=(max(6.0, len(names) * 0.45), max(5.0, len(names) * 0.45)), constrained_layout=True)
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        fig.colorbar(image, ax=ax, label="Spearman rank correlation")
        ax.set_title("Metric rank correlation")
        path = figures / "metric_correlation.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    distributions = [row for row in raw if row.get("partition") == "full" and row.get("metric") in {"taylor_residual", "high_frequency_energy_fraction", "spectral_entropy", "local_interpolation_error"}]
    if distributions:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
        labels = sorted({row["metric"] for row in distributions})
        data = [[float(row["value"]) for row in distributions if row["metric"] == label] for label in labels]
        ax.boxplot(data, tick_labels=labels, showmeans=True)
        ax.set_yscale("log")
        ax.set_ylabel("metric value (log scale)")
        ax.set_title("Per-structure/per-direction metric distributions")
        ax.tick_params(axis="x", rotation=35)
        path = figures / "metric_distributions.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    separation = [row for row in aggregate_rows if row["partition"] == "full"]
    if separation:
        metric_spread = []
        for metric in sorted({str(row["metric"]) for row in separation}):
            values = [float(row["median"]) for row in separation if row["metric"] == metric]
            if values:
                metric_spread.append((metric, (max(values) - min(values)) / (float(np.std(values)) + 1e-12)))
        if metric_spread:
            fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
            ax.bar([item[0] for item in metric_spread], [item[1] for item in metric_spread], color="#0072B2")
            ax.set_ylabel("range / across-model SD")
            ax.set_title("Model separation effect-size diagnostic")
            ax.tick_params(axis="x", rotation=35)
            path = figures / "model_separation_effect_size.png"
            fig.savefig(path, dpi=300)
            fig.savefig(path.with_suffix(".svg"))
            plt.close(fig)
            generated.append(str(path))

    normalization = [row for row in aggregate_rows if row["metric"] == "taylor_residual" and row["partition"] == "full"]
    if normalization:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        for norm in sorted({str(row["normalization"]) for row in normalization}):
            values = [float(row["median"]) for row in normalization if row["normalization"] == norm]
            ax.plot(range(len(values)), sorted(values), marker="o", linewidth=1.5, label=norm)
        ax.set_xlabel("sorted model index")
        ax.set_ylabel("median Taylor residual")
        ax.set_title("Normalization sensitivity")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        path = figures / "normalization_sensitivity.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    spectral = [row for row in aggregate_rows if row["metric"] in {"high_frequency_energy_fraction", "spectral_entropy", "low_order_reconstruction_residual"} and row["partition"] == "full"]
    if spectral:
        fig, ax = plt.subplots(figsize=(8.0, 4.5), constrained_layout=True)
        for metric in sorted({str(row["metric"]) for row in spectral}):
            values = [float(row["median"]) for row in spectral if row["metric"] == metric]
            ax.plot(range(len(values)), values, marker="o", label=metric)
        ax.set_xlabel("model index")
        ax.set_ylabel("spectral-complexity value")
        ax.set_title("Full-rotation spectral diagnostics")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        path = figures / "fourier_spectral_diagnostics.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))

    local = [row for row in raw if row.get("metric") == "taylor_residual" and row.get("normalization") == "response" and row.get("partition") == "full" and row.get("direction_deg") not in {"0", "0.0"}]
    if local:
        keys = sorted({(row.get("structure_id", ""), row.get("direction_deg", "")) for row in local})
        models = sorted({row.get("model_id", "") for row in local})
        matrix = np.full((len(keys), len(models)), np.nan)
        for i, key in enumerate(keys):
            for j, model in enumerate(models):
                values = [float(row["value"]) for row in local if (row.get("structure_id", ""), row.get("direction_deg", "")) == key and row.get("model_id") == model]
                if values:
                    matrix[i, j] = float(np.median(values))
        fig, ax = plt.subplots(figsize=(max(6.5, len(models) * 0.9), max(4.0, len(keys) * 0.32)), constrained_layout=True)
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="magma")
        ax.set_xticks(range(len(models)), models, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(keys)), [f"{structure}/az{direction}" for structure, direction in keys], fontsize=7)
        ax.set_title("Taylor residual by structure and tangent direction")
        fig.colorbar(image, ax=ax, label="median residual")
        path = figures / "structure_direction_heatmap.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        generated.append(str(path))
    return generated


def build_report(root: Path, raw: list[dict[str, str]], noise: list[dict[str, str]], aggregate_rows: list[dict[str, object]], figure_paths: list[str]) -> None:
    models = sorted({row["model_id"] for row in raw})
    metric_names = sorted({row["metric"] for row in raw})
    lines = ["# Directional Smoothness Metric Benchmark", "", "This report is an isolated diagnostic benchmark. The formal Directional Taylor Residual protocol and historical results are unchanged.", "", f"Models with scored outputs: {len(models)}", f"Candidate metrics: {', '.join(metric_names) if metric_names else 'none'}", ""]
    lines += ["## Evidence", "", "- Aggregation includes mean, median, p90 and worst case per model, structure, direction and partition.", "- CrI3 and NiBr2 are analyzed independently; absolute metric values are not compared across materials.", "- Fourier values are reported as Directional Spectral Complexity, not as an automatic physicality test.", "- No weighted composite smoothness score is constructed.", ""]
    lines += ["## Figures", ""] + [f"- `{Path(path).name}`" for path in figure_paths] + [""]
    lines += ["## Outputs", "", "- `response_summary.csv` contains full/local response amplitude summaries by structure, direction and partition.", "- `bootstrap_rank_intervals.csv` uses seed 42 and 1000 resamples.", "- `rank_stability.csv` contains Spearman and Kendall correlations.", "- `pareto.csv` marks non-dominated models across the three smoothness metrics; response amplitude is excluded.", ""]
    if noise:
        lines += ["## Noise floor", "", "The noise CSV records identical-input repeat differences for each structure and partition. Metrics near this floor should not be used for model selection.", ""]
    if not models:
        lines += ["## Status", "", "No model output has been scored yet. The root is prepared for resumable inference.", ""]
    (root / "Smoothness_Metric_Benchmark_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    raw, noise = aggregate(args.root)
    response_values = [float(row["response"]) for row in raw if row.get("metric") == "taylor_residual" and row.get("normalization") == "response"]
    pooled_global_scale = float(np.sqrt(np.mean(np.square(response_values)))) if response_values else 1.0
    global_rows: list[dict[str, str]] = []
    for row in raw:
        if row.get("metric") != "taylor_residual" or row.get("normalization") != "response":
            continue
        updated = dict(row)
        updated["normalization"] = "global"
        updated["global_scale"] = str(pooled_global_scale)
        updated["value"] = str(float(row["residual"]) / (pooled_global_scale + 1e-12))
        global_rows.append(updated)
    raw.extend(global_rows)
    write_csv(args.root / "raw_metric_rows.csv", [dict(row) for row in raw], ["model_id", "structure_id", "metric", "normalization", "scale_deg", "direction_deg", "support_scales_deg", "partition", "value", "residual", "response", "global_scale"])
    aggregate_rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    for row in raw:
        key = (row["model_id"], row["metric"], row["normalization"], row["scale_deg"], row["partition"])
        grouped[key].append(float(row["value"]))
    for (model, metric, normalization, scale, partition), values in grouped.items():
        aggregate_rows.append({"model_id": model, "metric": metric, "normalization": normalization, "scale_deg": scale, "partition": partition, **summary(values)})
    write_csv(args.root / "aggregate_metrics.csv", aggregate_rows)
    write_csv(args.root / "noise_robustness.csv", [dict(row) for row in noise], ["model_id", "structure_id", "partition", "noise_floor"])
    rank_rows: list[dict[str, object]] = []
    for metric in sorted({row["metric"] for row in raw}):
        rank = rank_map(raw, metric)
        for model, value in rank.items():
            rank_rows.append({"metric": metric, "model_id": model, "rank": value})
    write_csv(args.root / "rank_stability.csv", rank_rows)
    metric_values: dict[str, dict[str, float]] = {}
    for row in aggregate_rows:
        if row["partition"] == "full":
            metric_values.setdefault(str(row["metric"]), {})[str(row["model_id"])] = float(row["median"])
    correlation_rows = []
    names = sorted(metric_values)
    for left in names:
        for right in names:
            rho, kendall = rank_correlation(metric_values[left], metric_values[right])
            correlation_rows.append({"metric_a": left, "metric_b": right, "spearman": rho, "kendall": kendall})
    write_csv(args.root / "metric_correlation.csv", correlation_rows)
    normalization_rows: list[dict[str, object]] = []
    for metric in sorted({row["metric"] for row in raw}):
        by_norm: dict[str, dict[str, float]] = {}
        for row in aggregate_rows:
            if row["metric"] == metric and row["partition"] == "full":
                by_norm.setdefault(str(row["normalization"]), {})[str(row["model_id"])] = float(row["median"])
        norms = sorted(by_norm)
        for left in norms:
            for right in norms:
                rho, kendall = rank_correlation(by_norm[left], by_norm[right])
                normalization_rows.append({"metric": metric, "normalization_a": left, "normalization_b": right, "spearman": rho, "kendall": kendall})
    write_csv(args.root / "normalization_comparison.csv", normalization_rows)
    separation_rows: list[dict[str, object]] = []
    for metric in sorted({row["metric"] for row in aggregate_rows}):
        values = [float(row["median"]) for row in aggregate_rows if row["metric"] == metric and row["partition"] == "full"]
        if values:
            separation_rows.append({"metric": metric, "model_count": len(values), "median_spread": float(np.max(values) - np.min(values)), "median_iqr": float(np.percentile(values, 75) - np.percentile(values, 25)), "median_effect_size": float((np.max(values) - np.min(values)) / (np.std(values) + 1e-12))})
    write_csv(args.root / "model_separation.csv", separation_rows)
    write_response_summary(args.root)
    write_stability_and_pareto(args.root, raw, aggregate_rows)
    required_csv_headers = {
        "aggregate_metrics.csv": ["model_id", "metric", "normalization", "scale_deg", "partition", "mean", "median", "p90", "max"],
        "rank_stability.csv": ["metric", "model_id", "rank"],
        "metric_correlation.csv": ["metric_a", "metric_b", "spearman", "kendall"],
        "normalization_comparison.csv": ["metric", "normalization_a", "normalization_b", "spearman", "kendall"],
        "model_separation.csv": ["metric", "model_count", "median_spread", "median_iqr", "median_effect_size"],
    }
    for name, fields in required_csv_headers.items():
        path = args.root / name
        if not path.exists():
            write_csv(path, [], fields)
    figures = make_figures(args.root, raw, aggregate_rows)
    recommendation = {"status": "evidence_pending" if not raw else "requires_review", "recommended_metrics": [], "figures": figures, "notes": ["Recommendations are evidence-based and must not be replaced by a weighted composite score."]}
    (args.root / "recommendation.json").write_text(json.dumps(recommendation, indent=2) + "\n", encoding="utf-8")
    build_report(args.root, raw, noise, aggregate_rows, figures)
    print(json.dumps({"raw_rows": len(raw), "aggregate_rows": len(aggregate_rows), "figures": figures}, indent=2))


if __name__ == "__main__":
    main()
