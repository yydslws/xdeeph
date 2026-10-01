#!/usr/bin/env python3
"""Build basis size comparison tables and figures from existing run results."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.basis_size_metrics import FORMAL_PROTOCOL, finite, formal_summary, statistics
from run_management.experiment_manager import (
    basis_size_report_records,
    SUMMARY_FIELDS,
    ensure_basis_size_experiment,
    read_json,
    update_job_status,
    save_records,
    summary_rows,
    utc_now,
    write_json,
)

DIAGNOSTIC_PROTOCOL = "directional-response-benchmark-v2"
COLORS = {"gaussian": "#0072B2", "bessel": "#D55E00"}


def metric_summary(root: Path, model: str) -> dict:
    return formal_summary(root, model)


def response_rows(root: Path, model: str) -> list[dict]:
    payload = read_json(root / "models" / model / "response_curves.json", {})
    return [
        row
        for row in payload.get("curves", [])
        if row.get("profile") == "full_rotation"
        and finite(row.get("amplitude")) is not None
    ]


def response_summary(root: Path, model: str) -> dict:
    rows = response_rows(root, model)
    return {
        partition: statistics(
            [
                float(row["amplitude"])
                for row in rows
                if row.get("partition") == partition
            ]
        )
        for partition in ("full", "onsite", "hopping")
    }


def write_table(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {
                key: (
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                )
                for key, value in row.items()
            }
            for row in rows
        )


def write_basis_size_summary(
    lifecycle_root: Path, material: str, records: list[dict]
) -> list[dict]:
    rows = summary_rows(records)
    target = lifecycle_root.parent / "results/summaries/basis-size-comparison"
    write_table(target / f"{material}.csv", rows, SUMMARY_FIELDS)
    write_json(
        target / f"{material}.json",
        {
            "protocol_id": FORMAL_PROTOCOL,
            "response_protocol_id": DIAGNOSTIC_PROTOCOL,
            "material": material,
            "generated_at": utc_now(),
            "rows": rows,
            "ranking_scope": "material + stage + budget; current manifest candidates only",
        },
    )
    fields = [
        "stage",
        "budget",
        "basis_type",
        "basis_num",
        "absolute_basis_num",
        "validation_mae",
        "test_mae",
        "accuracy_gate_pass",
        "directional_taylor_residual_mean",
        "directional_taylor_residual_median",
        "directional_taylor_residual_p90",
        "directional_taylor_residual_worst",
        "directional_taylor_residual_worst_structure",
        "pareto_status",
        "run_id",
    ]
    lines = [
        f"# {material} Basis Size Comparison",
        "",
        f"Formal metric: `{FORMAL_PROTOCOL}`, arithmetic mean; missing data remains unavailable.",
        "MAE filter: MAE <= 1.20 * best completed MAE within material, stage and budget.",
        "Accuracy-smoothness trade-off (Pareto front) uses MAE and the formal mean residual.",
        "Response amplitude is diagnostic. Historical rows remain visible outside current ranking.",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join("---" for _ in fields) + "|",
    ]
    lines.extend(
        "| "
        + " | ".join(
            str(row.get(field) if row.get(field) is not None else "")
            for field in fields
        )
        + " |"
        for row in rows
    )
    (target / f"{material}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def save_figure(
    fig, destination: Path, stem: str, rows: list[dict], metadata: dict
) -> list[str]:
    path = destination / stem
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    fields = sorted({key for row in rows for key in row}) or ["run_id"]
    write_table(path.with_suffix(".csv"), rows, fields)
    write_json(path.with_suffix(".json"), {**metadata, "rows": rows})
    return [
        str(path.with_suffix(suffix)) for suffix in (".png", ".svg", ".csv", ".json")
    ]


def basis_size_figures(root: Path, rows: list[dict], output_root: Path | None = None) -> list[str]:
    output_root = output_root or root
    groups = defaultdict(list)
    for row in rows:
        groups[(row["stage"], row["budget"])].append(row)
    generated = []
    for (stage, budget), group in sorted(groups.items(), key=lambda item: str(item[0])):
        destination = output_root / "figures" / f"{stage}-budget{budget}"
        material = group[0]["material"]
        metadata = {
            "material": material,
            "stage": stage,
            "budget": budget,
            "formal_protocol": FORMAL_PROTOCOL,
            "generated_at": utc_now(),
        }
        for metric, label, stem in (
            ("validation_mae", "Validation MAE", "basis_num_vs_mae"),
            (
                "directional_taylor_residual_mean",
                "Directional Taylor Residual (mean)",
                "basis_num_vs_taylor_residual",
            ),
        ):
            fig, axes = plt.subplots(
                1, 2, figsize=(10, 4), constrained_layout=True, sharey=True
            )
            for ax, family in zip(axes, ("gaussian", "bessel")):
                subset = sorted(
                    (
                        row
                        for row in group
                        if row["basis_type"] == family
                        and finite(row.get(metric)) is not None
                        and finite(row.get("absolute_basis_num")) is not None
                    ),
                    key=lambda row: row["absolute_basis_num"],
                )
                if subset:
                    complete = [
                        row for row in subset if row["training_status"] == "completed"
                    ]
                    ax.plot(
                        [row["absolute_basis_num"] for row in complete],
                        [row[metric] for row in complete],
                        "o-",
                        color=COLORS[family],
                    )
                    for row in subset:
                        if row["training_status"] != "completed":
                            ax.scatter(
                                row["absolute_basis_num"],
                                row[metric],
                                facecolors="none",
                                edgecolors=COLORS[family],
                            )
                            ax.annotate(
                                "incomplete",
                                (row["absolute_basis_num"], row[metric]),
                                xytext=(0, 6),
                                textcoords="offset points",
                                ha="center",
                                fontsize=8,
                            )
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "Formal evaluation unavailable"
                        if "taylor" in metric
                        else "Accuracy unavailable",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=10,
                    )
                ax.set(xlabel="Absolute basis_num", ylabel=label, title=family.title())
                ax.grid(alpha=0.2)
            fig.suptitle(f"{material} | {stage} | budget {budget}", fontsize=12)
            generated.extend(save_figure(fig, destination, stem, group, metadata))

        fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        plotted = []
        for row in group:
            x, y = (
                finite(row.get("validation_mae")),
                finite(row.get("directional_taylor_residual_mean")),
            )
            if (
                x is None
                or y is None
                or row.get("pareto_status")
                not in {"pareto", "dominated", "gate_failed"}
            ):
                continue
            family = row["basis_type"]
            ax.scatter(
                x,
                y,
                color=COLORS.get(family, "#777777"),
                s=50,
                marker="o" if row["pareto_status"] == "pareto" else "x",
            )
            ax.annotate(
                f"{family} n{row['absolute_basis_num']}",
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )
            plotted.append(row)
        if not plotted:
            ax.text(
                0.5,
                0.5,
                "Formal evaluation unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set(
            xlabel="Validation MAE",
            ylabel="Directional Taylor Residual (mean)",
            title=f"{material} | {stage} | budget {budget}",
        )
        ax.grid(alpha=0.2)
        generated.extend(
            save_figure(fig, destination, "accuracy_smoothness_pareto", group, metadata)
        )

        # Fixed ordering selects a display example without selecting a best model.
        representative = next(
            (
                row
                for row in sorted(group, key=lambda row: row["run_id"])
                if response_rows(root, row["run_id"])
            ),
            None,
        )
        curves = response_rows(root, representative["run_id"]) if representative else []
        structure = min(
            (str(row.get("structure_id", "")) for row in curves), default=""
        )
        curves = [
            row for row in curves if str(row.get("structure_id", "")) == structure
        ]
        direction = min(
            (float(row.get("direction_deg", 0)) for row in curves), default=0
        )
        curves = [
            row for row in curves if float(row.get("direction_deg", 0)) == direction
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        for partition, color in zip(
            ("full", "onsite", "hopping"), ("#009E73", "#0072B2", "#D55E00")
        ):
            by_angle = defaultdict(list)
            for row in curves:
                if row.get("partition") == partition:
                    by_angle[float(row["angle_deg"])].append(float(row["amplitude"]))
            angles = sorted(by_angle)
            if angles:
                ax.plot(
                    angles,
                    [sum(by_angle[a]) / len(by_angle[a]) for a in angles],
                    label=partition,
                    color=color,
                )
        if ax.lines:
            ax.legend(frameon=False)
        else:
            ax.text(
                0.5,
                0.5,
                "Directional response unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set(
            xlabel="Direction angle (deg), fixed |m|",
            ylabel="||H(theta) - H(theta0)||",
            title=f"{representative['run_id'] if representative else material}\nstructure {structure} | {stage}",
        )
        ax.grid(alpha=0.2)
        generated.extend(
            save_figure(
                fig,
                destination,
                "representative_directional_response",
                curves,
                {
                    **metadata,
                    "structure_id": structure,
                    "direction_deg": direction,
                    "selection": "lexicographic run and structure; display example only",
                },
            )
        )
    write_json(
        output_root / "figure-manifest.json",
        {"figures": generated, "groups": len(groups), "protocol": FORMAL_PROTOCOL},
    )
    # Refresh the former unscoped short-scan projection with the corrected formal metric.
    short_groups = sorted((output_root / "figures").glob("short-budget*"))
    if len(short_groups) == 1:
        for path in short_groups[0].iterdir():
            if (
                path.suffix in {".png", ".svg", ".csv", ".json"}
                and (output_root / "figures" / path.name).exists()
            ):
                shutil.copy2(path, output_root / "figures" / path.name)
    return generated


def sync(root: Path, material: str, lifecycle_root: Path) -> dict:
    if lifecycle_root.name == "lifecycle":
        lifecycle_root = lifecycle_root.parent
    project = lifecycle_root.parent
    records = update_job_status(project, material, plan_benchmarks=False)
    selected = basis_size_report_records(records)
    for record in selected:
        if record.get("current_capacity_candidate"):
            record.setdefault("directional_benchmark", {}).update(
                {
                    "protocol_id": DIAGNOSTIC_PROTOCOL,
                    "response_summary": response_summary(root, record["run_id"]),
                    "result_path": str(root / "models" / record["run_id"]),
                    "response_profile": "full_rotation",
                }
            )
    save_records(project, selected)
    rows = write_basis_size_summary(lifecycle_root, material, selected)
    current_ids = {
        record["run_id"]
        for record in selected
        if record.get("current_capacity_candidate")
    }
    current = [row for row in rows if row["run_id"] in current_ids]
    output_root = project / "results/summaries/basis-size-comparison" / material
    figures = basis_size_figures(root, current, output_root)
    experiment = ensure_basis_size_experiment(project, material)
    experiment["included_runs"] = sorted(current_ids)
    experiment["historical_runs"] = sorted(
        record["run_id"]
        for record in selected
        if not record.get("current_capacity_candidate")
    )
    experiment["formal_protocol"] = FORMAL_PROTOCOL
    write_json(
        lifecycle_root
        / "status-sync/experiments"
        / experiment["experiment_id"]
        / "coverage.json",
        {"included_runs": experiment["included_runs"],
         "historical_runs": experiment["historical_runs"], "formal_protocol": FORMAL_PROTOCOL},
    )
    historical = [
        record for record in selected if not record.get("current_capacity_candidate")
    ]
    migration = {
        "material": material,
        "historical_count": len(historical),
        "resolved": sum(
            record["basis"]["basis_num_status"] == "resolved" for record in historical
        ),
        "unknown": sum(
            record["basis"]["basis_num_status"] == "unknown" for record in historical
        ),
        "policy": "explicit index, config or model metadata only; aliases never inferred",
    }
    write_json(
        lifecycle_root / "status-sync" / "capacity-scan" / f"{material}-migration.json",
        migration,
    )
    result = {
        "material": material,
        "current_runs": len(current),
        "summary_rows": len(rows),
        "formal_available": sum(
            finite(row["directional_taylor_residual_mean"]) is not None
            for row in current
        ),
        "figure_files": len(figures),
        "migration": migration,
    }
    write_json(output_root / "lifecycle_sync.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Existing auxiliary benchmark root"
    )
    parser.add_argument("--material", choices=("CrI3", "NiBr2"), required=True)
    parser.add_argument(
        "--control-root", "--lifecycle-root",
        dest="control_root",
        type=Path,
        default=Path("/share/lws/projects/xdeeph/control"),
    )
    args = parser.parse_args()
    print(json.dumps(sync(args.root, args.material, args.control_root), indent=2))


if __name__ == "__main__":
    main()
