#!/usr/bin/env python3
"""Export unified two-objective capacity Pareto data, without selecting winners."""

import argparse
from pathlib import Path

from capacity_metrics import FORMAL_PROTOCOL
from experiment_lifecycle import read_json, write_json
from sync_capacity_benchmark import sync, write_table


def write_outputs(root: Path) -> None:
    manifest = read_json(root / "manifest.json", {})
    if manifest.get("metric_version") != FORMAL_PROTOCOL:
        raise RuntimeError(
            "Capacity Pareto requires the formal se-taylor-v1 evaluation root"
        )
    material = manifest["material"]
    project = root.parents[3]
    diagnostic = (
        project
        / "results"
        / material
        / "directional-metric-benchmark-capacity-scan-20260930/capacity-scan"
    )
    lifecycle = project / "control/lifecycle"
    sync(diagnostic, material, lifecycle)
    rows = read_json(lifecycle / "summary/capacity-scan" / f"{material}.json")["rows"]
    stage = "long" if root.name.endswith("-long") else "short"
    rows = [
        row
        for row in rows
        if row["experiment_type"] == "basis_capacity_scan" and row["stage"] == stage
    ]
    fields = [
        "run_id",
        "basis_type",
        "basis_num",
        "absolute_basis_num",
        "stage",
        "budget",
        "validation_mae",
        "accuracy_gate_pass",
        "directional_taylor_residual_mean",
        "pareto_status",
    ]
    write_table(root / "pareto-candidates.csv", rows, fields)
    write_json(
        root / "pareto-summary.json",
        {
            "protocol": FORMAL_PROTOCOL,
            "factor": 1.20,
            "stage": stage,
            "rows": rows,
            "pareto_candidates": [
                row["run_id"] for row in rows if row["pareto_status"] == "pareto"
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write_outputs(parser.parse_args().root)
