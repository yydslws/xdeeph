#!/usr/bin/env python3
"""Build the completed xDeepH short-run smoothness figure package.

The script is intentionally read-only with respect to its inputs.  It consumes
snapshots of finalized CSV/JSON evidence and precomputed onsite figures; it
does not invoke inference, training, or scoring.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image


COLORS = {
    "gaussian": "#007C7A",
    "bessel": "#D97824",
    "other": "#6B7280",
    "ink": "#1F2937",
    "grid": "#D1D5DB",
    "gate": "#A4471C",
}
METRICS = ["se_tangent", "se_radial", "se_full", "se_onsite", "se_nearest"]
METRIC_LABELS = ["SE tangent\n(main)", "SE radial", "SE full", "SE onsite", "SE nearest"]

# `basis_num=0` denotes the default Gaussian c4 configuration in the CrI3
# sweep.  It is not a zero-channel basis.  Keep the sweep membership explicit
# so unrelated Gaussian runs (for example, wide-batch-4 and irreps-wide) do
# not enter the basis-size comparison.
BASIS_SWEEP_MULTIPLIERS = {
    "CrI3": {
        "basis-gaussian-c2": 2.0,
        "basis-gaussian-c3": 3.0,
        "wide-blocks-5": 4.0,
        "basis-gaussian-c6": 6.0,
        "basis-bessel-c2": 2.0,
        "basis-bessel-c3": 3.0,
        "basis-bessel-c4": 4.0,
    },
    "NiBr2": {
        "basis-gaussian-c2": 2.0,
        "basis-gaussian-c3": 3.0,
        "basis-bessel-c2": 2.0,
        "basis-bessel-c3": 3.0,
        "basis-bessel-c4": 4.0,
    },
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def read_csv(data_dir: Path, relative: str) -> pd.DataFrame:
    path = data_dir / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def base_metadata(stem: str, source_files: list[str], description: str, **extra: object) -> dict[str, object]:
    return {
        "figure_id": stem,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "description": description,
        "source_files": source_files,
        "scope": "completed 44k-step short runs only; no queued, cancelled, failed, or unfinished long runs",
        **extra,
    }


def write_figure(fig: plt.Figure, output_dir: Path, stem: str, metadata: dict[str, object], csv_data: pd.DataFrame | None = None) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if csv_data is not None:
        csv_data.to_csv(output_dir / f"{stem}.csv", index=False)
    (output_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def finalized_rows(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result = result[(result["status"] == "done") & (result["budget"] == 44000)]
    required = ["val_mae", "se_tangent", "se_full", "se_radial", "se_onsite", "se_nearest"]
    if result[required].isna().any().any():
        raise ValueError("Final result rows contain missing metric values")
    return result


def short_name(model: str) -> str:
    return model.replace("basis-", "").replace("wide-", "wide-")


def plot_mae_se(frame: pd.DataFrame, material: str, output_dir: Path) -> None:
    rows = finalized_rows(frame).sort_values("se_tangent").copy()
    scale_mae = 1e5
    scale_se = 1e3 if material == "CrI3" else 1e4
    best_mae = float(rows["best_val_mae"].iloc[0])
    gate = 1.10 * best_mae
    fig, ax = plt.subplots(figsize=(6.9, 4.7), constrained_layout=True)
    for basis, subset in rows.groupby("basis_type", dropna=False):
        color = COLORS.get(str(basis), COLORS["other"])
        ax.scatter(subset["val_mae"] * scale_mae, subset["se_tangent"] * scale_se,
                   s=58, color=color, edgecolor="white", linewidth=0.7,
                   label=str(basis).capitalize(), zorder=3)
    ax.axvline(gate * scale_mae, color=COLORS["gate"], linestyle="--", linewidth=1.4, label="MAE 10% gate")
    focus = ["wide-batch-4", "basis-bessel-c4", "basis-gaussian-c6", "irreps-wide"] if material == "CrI3" else ["basis-gaussian-c2", "basis-bessel-c4"]
    offsets = {"wide-batch-4": (7, -16), "basis-bessel-c4": (7, 8), "basis-gaussian-c6": (7, -2), "irreps-wide": (7, 8), "basis-gaussian-c2": (7, -15)}
    for _, row in rows[rows["model_id"].isin(focus)].iterrows():
        x, y = row["val_mae"] * scale_mae, row["se_tangent"] * scale_se
        ax.annotate(short_name(str(row["model_id"])), (x, y), xytext=offsets.get(str(row["model_id"]), (7, 7)),
                    textcoords="offset points", fontsize=8, color=COLORS["ink"], weight="bold")
    ax.set_xlabel(r"Validation MAE ($\times 10^{-5}$)")
    ax.set_ylabel(rf"SE tangent ($\times 10^{{-{3 if material == 'CrI3' else 4}}}$)")
    ax.set_title(f"{material}: accuracy and tangent smoothness")
    ax.grid(color=COLORS["grid"], alpha=0.65, linewidth=0.7)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.text(0.02, 0.04, "Lower-left is preferred within this material.", transform=ax.transAxes, fontsize=8, color=COLORS["ink"])
    stem = f"{'01' if material == 'CrI3' else '02'}_{material.lower()}_mae_vs_se_tangent"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"{material}/results.csv", f"{material}/smoothness-ranking.csv"],
        "Validation MAE versus the primary material-internal SE tangent ranking metric.",
        model_count=len(rows), mae_gate=gate, se_scale=scale_se,
    ), rows)


def plot_basis_trend(frame: pd.DataFrame, material: str, output_dir: Path) -> None:
    rows = finalized_rows(frame).copy()
    multiplier_map = BASIS_SWEEP_MULTIPLIERS[material]
    rows["basis_multiplier"] = rows["model_id"].map(multiplier_map)
    rows = rows.dropna(subset=["basis_multiplier"])
    if rows.empty:
        raise ValueError(f"No configured basis-sweep rows for {material}")
    scale = 1e3 if material == "CrI3" else 1e4
    fig, ax = plt.subplots(figsize=(6.9, 4.7), constrained_layout=True)
    for basis, marker in [("gaussian", "o"), ("bessel", "D")]:
        subset = rows[rows["basis_type"] == basis].sort_values("basis_multiplier")
        if subset.empty:
            continue
        ax.plot(subset["basis_multiplier"], subset["se_tangent"] * scale,
                color=COLORS[basis], marker=marker, markersize=6.5, linewidth=2,
                label=basis.capitalize())
        for _, row in subset.iterrows():
            label = f"{int(row['basis_multiplier'])}C"
            if material == "CrI3" and row["model_id"] == "wide-blocks-5":
                label = "4C default"
            ax.annotate(label, (row["basis_multiplier"], row["se_tangent"] * scale),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=COLORS[basis])
    ax.set_xticks([2, 3, 4, 6], ["2C", "3C", "4C", "6C"])
    ax.set_xlabel("basisnum / max channels")
    ax.set_ylabel(rf"SE tangent ($\times 10^{{-{3 if material == 'CrI3' else 4}}}$)")
    ax.set_title(f"{material}: basis size trend")
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.7, linewidth=0.7)
    ax.legend(frameon=False)
    ax.text(0.02, 0.05, "Missing configurations are not interpolated.", transform=ax.transAxes, fontsize=8, color=COLORS["ink"])
    stem = f"{'03' if material == 'CrI3' else '04'}_{material.lower()}_basis_trend"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"{material}/results.csv"], "Material-internal basis-sweep trend for SE tangent.",
        model_count=len(rows), se_scale=scale,
        basis_sweep_multipliers=multiplier_map,
        default_basis_mapping="CrI3 wide-blocks-5: basis_num=0 encodes Gaussian-c4 default" if material == "CrI3" else None,
    ), rows)


def plot_metric_profile(frame: pd.DataFrame, material: str, output_dir: Path) -> None:
    rows = finalized_rows(frame).sort_values("se_tangent").copy()
    values = rows[METRICS].astype(float)
    normalized = (values - values.min()) / (values.max() - values.min())
    cmap = LinearSegmentedColormap.from_list("lower_better", ["#0F766E", "#EAF2F0", "#B45309"])
    fig, ax = plt.subplots(figsize=(8.1, max(3.8, len(rows) * 0.43 + 1.7)), constrained_layout=True)
    image = ax.imshow(normalized.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(METRICS)), METRIC_LABELS)
    ax.set_yticks(range(len(rows)), [short_name(model) for model in rows["model_id"]])
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    for i in range(len(rows)):
        for j, metric in enumerate(METRICS):
            value = values.iloc[i, j]
            text = f"{value:.2e}"
            color = "white" if normalized.iloc[i, j] < 0.22 else COLORS["ink"]
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
    ax.set_title(f"{material}: smoothness diagnostic profile")
    ax.set_xlabel("Each column min-max normalized within this material; lower is better")
    ax.axvline(0.5, color="white", linewidth=3)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02)
    colorbar.set_label("relative metric value")
    stem = f"{'05' if material == 'CrI3' else '06'}_{material.lower()}_metric_profile"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"{material}/results.csv"], "Per-model smoothness metric profile; normalized only within the named material.",
        model_count=len(rows), primary_metric="se_tangent", diagnostics=METRICS[1:],
    ), rows)


def plot_snr(detail: pd.DataFrame, ranking: pd.DataFrame, material: str, output_dir: Path) -> None:
    eligible = set(ranking.loc[ranking["ranking_eligible"], "model_id"])
    rows = detail[(detail["direction"].isin(["tangent_1", "tangent_2"])) & (detail["partition"] == "full_canonical")].copy()
    rows = rows[rows["model_id"].isin(eligible)]
    structures = sorted(rows["structure_id"].astype(str).unique())
    models = ranking.sort_values("rank")["model_id"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(10.1, max(5.8, len(models) * 0.6 + 1.7)), sharey=True, constrained_layout=True)
    for ax, structure in zip(axes.flat, structures, strict=False):
        subset = rows[rows["structure_id"].astype(str) == structure]
        for y, model in enumerate(models):
            record = subset[subset["model_id"] == model]
            basis = ranking.loc[ranking["model_id"] == model, "basis_type"].iloc[0]
            for direction, marker in [("tangent_1", "o"), ("tangent_2", "^")]:
                selected = record[record["direction"] == direction]
                if not selected.empty:
                    ax.scatter(float(selected["snr"].iloc[0]), y, marker=marker, s=42,
                               color=COLORS.get(str(basis), COLORS["other"]), edgecolor="white", linewidth=0.5, zorder=3)
        ax.axvline(10, color=COLORS["gate"], linestyle="--", linewidth=1.2)
        ax.set_xscale("log")
        ax.set_title(f"structure {structure}", fontsize=10)
        ax.grid(axis="x", color=COLORS["grid"], alpha=0.7, linewidth=0.7)
        ax.set_xlabel("tangent SNR (log scale)")
    axes[0, 0].text(0.05, 0.94, "circle: tangent 1\ntriangle: tangent 2\ndashed: SNR = 10",
                    transform=axes[0, 0].transAxes, va="top", fontsize=7.5, color=COLORS["ink"])
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(models)), [short_name(model) for model in models])
        ax.invert_yaxis()
    for ax in axes[:, 1]:
        ax.set_yticks(range(len(models)))
        ax.tick_params(labelleft=False)
        ax.invert_yaxis()
    fig.suptitle(f"{material}: tangent SNR reliability check", weight="bold")
    stem = f"{'07' if material == 'CrI3' else '08'}_{material.lower()}_tangent_snr"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"{material}/metrics-detail.csv", f"{material}/smoothness-ranking.csv"],
        "Full-canonical tangent SNR values for ranked models and validation structures.",
        model_count=len(models), reliable_threshold=10, point_count=len(rows),
    ), rows)


def copy_onsite_figure(data_dir: Path, output_dir: Path) -> None:
    stem = "09_cri3_onsite_rotation_representative"
    source_svg = data_dir / "CrI3" / "onsite_circle.svg"
    source_png = data_dir / "CrI3" / "onsite_circle.png"
    source_csv = data_dir / "CrI3" / "onsite_circle.csv"
    source_json = data_dir / "CrI3" / "onsite_circle.json"
    if not source_svg.exists() or not source_png.exists():
        raise FileNotFoundError("The completed representative onsite circle is missing")
    shutil.copy2(source_svg, output_dir / f"{stem}.svg")
    # Preserve the completed evidence pixels while standardizing delivery metadata.
    with Image.open(source_png) as image:
        image.save(output_dir / f"{stem}.png", dpi=(300, 300))
    shutil.copy2(source_csv, output_dir / f"{stem}.csv")
    source_metadata = json.loads(source_json.read_text(encoding="utf-8"))
    converted = False
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(output_dir / f"{stem}.pdf"), str(source_svg)], check=True)
        converted = True
    else:
        figure, axis = plt.subplots(figsize=(8.0, 5.6))
        axis.imshow(plt.imread(source_png))
        axis.axis("off")
        figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(figure)
    metadata = base_metadata(stem, ["CrI3/onsite_circle.csv", "CrI3/onsite_circle.json"],
                             "Representative completed 73-angle CrI3 onsite trajectory, not a multi-model comparison.",
                             rendered_from_existing_svg=converted, source_protocol=source_metadata)
    (output_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def plot_radial(data_dir: Path, output_dir: Path) -> None:
    rows = read_csv(data_dir, "CrI3/radial_onsite_response.csv").sort_values("delta_magnitude")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.25), constrained_layout=True)
    axes[0].axhline(0, color="#777777", linewidth=0.8)
    axes[0].axvline(0, color="#777777", linewidth=0.8)
    axes[0].plot(rows["delta_magnitude"], rows["delta_h_x"], "o-", color="#0072B2", label=r"$\Delta h_x$")
    axes[0].plot(rows["delta_magnitude"], rows["delta_h_y"], "s-", color="#D55E00", label=r"$\Delta h_y$")
    axes[0].set_xlabel(r"$|m|-|m_0|$ ($\mu_B$)")
    axes[0].set_ylabel("spin onsite response change (eV)")
    axes[0].set_title("spin-mixing components")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)
    axes[1].axvline(0, color="#777777", linewidth=0.8)
    axes[1].plot(rows["delta_magnitude"], rows["delta_block_frobenius"], "o-", color="#009E73")
    axes[1].set_xlabel(r"$|m|-|m_0|$ ($\mu_B$)")
    axes[1].set_ylabel(r"$\|H_{onsite}-H_{onsite,0}\|_F$ (eV)")
    axes[1].set_title("full onsite-block residual")
    axes[1].grid(alpha=0.25)
    fig.suptitle("CrI3 | structure 20_7 | Cr(0) | orbital 11 | radial response", weight="bold")
    stem = "10_cri3_radial_onsite_response"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, ["CrI3/radial_onsite_response.csv"], "Representative radial diagnostic. It is not the primary smoothness ranking metric.", point_count=len(rows),
    ), rows)


def filter_short_panels(frame: pd.DataFrame, panel_col: str) -> pd.DataFrame:
    panel_lower = frame[panel_col].astype(str).str.lower()
    return frame[~panel_lower.str.contains("long|partial|cancelled")].copy()


def plot_training_sweeps(frame: pd.DataFrame, material: str, output_dir: Path, panel_col: str, run_col: str) -> pd.DataFrame:
    rows = filter_short_panels(frame, panel_col)
    panels = list(rows[panel_col].drop_duplicates())
    ncols = len(panels) if len(panels) <= 3 else 2
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.45 * nrows), constrained_layout=True)
    axes_list = list(np.atleast_1d(axes).flat)
    for axis, panel in zip(axes_list, panels, strict=False):
        subset = rows[rows[panel_col] == panel]
        for run, series in subset.groupby(run_col):
            axis.plot(series["optimizer_steps"], series["val_loss"], linewidth=1.55, label=str(run))
        axis.set_title(str(panel).replace(" (44k-step scheduler)", ""), fontsize=10)
        axis.set_xlabel("optimizer steps")
        axis.set_ylabel("validation MAE")
        axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.35)
        axis.legend(frameon=False, fontsize=7, ncol=1)
    for axis in axes_list[len(panels):]:
        axis.set_visible(False)
    fig.suptitle(f"{material}: completed short-run validation sweeps", weight="bold")
    stem = f"{'11' if material == 'CrI3' else '12'}_{material.lower()}_training_sweeps"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"training/{material.lower()}_validation_loss_curves.csv"], "Completed short-run validation curves grouped by hyperparameter sweep.",
        panel_count=len(panels), run_count=rows[run_col].nunique(),
    ), rows)
    return rows


def plot_training_overview(rows: pd.DataFrame, material: str, output_dir: Path, panel_col: str, run_col: str) -> None:
    panels = list(rows[panel_col].drop_duplicates())
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 3.6), sharey=True, constrained_layout=True)
    for axis, panel in zip(np.atleast_1d(axes), panels, strict=False):
        subset = rows[rows[panel_col] == panel]
        for run, series in subset.groupby(run_col):
            axis.plot(series["optimizer_steps"], series["val_loss"], linewidth=1.35, alpha=0.9, label=str(run))
        axis.set_title(str(panel).split(" (")[0], fontsize=9)
        axis.set_xlabel("optimizer steps")
        axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.3)
        axis.legend(frameon=False, fontsize=6.7)
    np.atleast_1d(axes)[0].set_ylabel("validation MAE")
    fig.suptitle(f"{material}: completed short-run training overview", weight="bold")
    stem = f"{'13' if material == 'CrI3' else '14'}_{material.lower()}_training_overview"
    write_figure(fig, output_dir, stem, base_metadata(
        stem, [f"training/{material.lower()}_validation_loss_curves.csv"], "Material-level overview of completed short-run validation curves only.",
        panel_count=len(panels),
    ), rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cri3_results = read_csv(args.data_dir, "CrI3/results.csv")
    cri3_ranking = read_csv(args.data_dir, "CrI3/smoothness-ranking.csv")
    cri3_detail = read_csv(args.data_dir, "CrI3/metrics-detail.csv")
    nibr2_results = read_csv(args.data_dir, "NiBr2/results.csv")
    nibr2_ranking = read_csv(args.data_dir, "NiBr2/smoothness-ranking.csv")
    nibr2_detail = read_csv(args.data_dir, "NiBr2/metrics-detail.csv")

    if len(finalized_rows(cri3_results)) != 9 or len(finalized_rows(nibr2_results)) != 5:
        raise ValueError("Expected 9 finalized CrI3 and 5 finalized NiBr2 short-run models")
    if not (nibr2_ranking["tangent_reliable_points"] == 8).all():
        raise ValueError("Every NiBr2 ranked model must have 8 reliable tangent points")

    plot_mae_se(cri3_results, "CrI3", args.output_dir)
    plot_mae_se(nibr2_results, "NiBr2", args.output_dir)
    plot_basis_trend(cri3_results, "CrI3", args.output_dir)
    plot_basis_trend(nibr2_results, "NiBr2", args.output_dir)
    plot_metric_profile(cri3_results, "CrI3", args.output_dir)
    plot_metric_profile(nibr2_results, "NiBr2", args.output_dir)
    plot_snr(cri3_detail, cri3_ranking, "CrI3", args.output_dir)
    plot_snr(nibr2_detail, nibr2_ranking, "NiBr2", args.output_dir)
    copy_onsite_figure(args.data_dir, args.output_dir)
    plot_radial(args.data_dir, args.output_dir)

    cri3_training = read_csv(args.data_dir, "training/cri3_validation_loss_curves.csv")
    nibr2_training = read_csv(args.data_dir, "training/nibr2_validation_loss_curves.csv")
    cri3_short = plot_training_sweeps(cri3_training, "CrI3", args.output_dir, "panel", "run_id")
    nibr2_short = plot_training_sweeps(nibr2_training, "NiBr2", args.output_dir, "panel", "run")
    plot_training_overview(cri3_short, "CrI3", args.output_dir, "panel", "run_id")
    plot_training_overview(nibr2_short, "NiBr2", args.output_dir, "panel", "run")

    manifest = {
        "package": "xDeepH smoothness progress figure package",
        "figure_count": 14,
        "contents": [path.stem for path in sorted(args.output_dir.glob("*.png"))],
        "source_only": True,
        "primary_metric": "SE_tangent",
        "cross_material_comparison": "prohibited for absolute SE values",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
