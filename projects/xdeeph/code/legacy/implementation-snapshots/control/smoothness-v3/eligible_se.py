#!/share/lws/environments/deeph/bin/python
"""Submit and report smoothness evaluations for all accuracy-eligible v3 runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import basis
import basis_se
from ranking import rank_rows


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
TOOLS = Path(os.environ.get("XDEEPH_TOOLS_ROOT", "/share/lws/projects/xdeeph/code/smoothness-v3"))
PYTHON = Path("/share/lws/environments/deeph/bin/python")
ACCURACY_TOLERANCE = 0.10
METRIC_VERSION = "se-taylor-v1"
METRIC_FIELDS = ("se_full", "se_onsite", "se_nearest", "se_radial", "se_tangent")
RESULT_FIELDS = (
    "model_id", "backbone_run", "basis_type", "basis_num", "budget", "val_mae",
    "best_val_mae", "accuracy_gate", "runtime_id", "se_full", "se_onsite",
    "se_nearest", "se_radial", "se_tangent", "unreliable_points",
    "tangent_points", "radial_points", "unreliable_tangent_points",
    "unreliable_radial_points", "radial_response_norm_median",
    "radial_response_norm_min", "radial_snr_median", "radial_snr_min",
    "radial_sensitivity_status", "metric_version", "total_points", "status",
)


def evaluation_root(material: str) -> Path:
    configured = os.environ.get("SMOOTHNESS_EVALUATION_ROOT")
    if configured:
        return Path(configured)
    return ROOT / material / "evaluations-v3" / "magnetic-smoothness"


def eligible_groups(rows: list[dict[str, str]], tolerance: float = ACCURACY_TOLERANCE) -> list[dict[str, object]]:
    """Select completed runs within tolerance of each runtime/budget group."""
    groups: dict[tuple[str, str], list[tuple[float, dict[str, str]]]] = {}
    for row in rows:
        if row.get("status") != "done":
            continue
        try:
            value = float(row["val_mae"])
        except (KeyError, TypeError, ValueError):
            continue
        key = (row.get("runtime_id", ""), row.get("budget", ""))
        groups.setdefault(key, []).append((value, row))

    selected: list[dict[str, object]] = []
    for (runtime_id, budget), values in sorted(groups.items()):
        best = min(value for value, _ in values)
        runs = [row for value, row in values if value <= (1.0 + tolerance) * best]
        selected.append({
            "runtime_id": runtime_id,
            "budget": budget,
            "best_val_mae": best,
            "accuracy_gate_value": (1.0 + tolerance) * best,
            "runs": sorted(runs, key=lambda row: (float(row["val_mae"]), row["run_id"])),
        })
    return selected


def selected_runs(material: str) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    basis.refresh(material)
    groups = eligible_groups(basis.read_rows(material))
    return [run for group in groups for run in group["runs"]], groups  # type: ignore[list-item]


def score_complete(material: str, run_id: str) -> bool:
    path = evaluation_root(material) / "results.csv"
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row.get("model_id") == run_id:
                return row.get("status") == "done" and row.get("metric_version") == METRIC_VERSION and all(row.get(field) for field in METRIC_FIELDS)
    return False


def archive_incomplete(material: str, run_id: str, profile: str) -> Path | None:
    """Move an unusable infer directory aside before creating a clean retry."""
    root = evaluation_root(material)
    destination = root / "jobs" / run_id / profile
    if not destination.exists() or basis_se.complete_outputs(material, run_id, profile):
        return None
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = root / "failures" / run_id / f"{profile}-{timestamp}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(destination), str(archive))
    return archive


def submit_controller(material: str, run_id: str, stage: str, script: Path, dependency: str | None = None) -> str:
    command = ["sbatch", "--parsable", f"--job-name=xDeepH-v3-smoothness-{material}-{run_id}-{stage}"]
    if dependency:
        command.append(f"--dependency={dependency}")
    command.extend((str(script), material, run_id))
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return result.stdout.strip().split(";", 1)[0]


def schedule_run(material: str, run_id: str) -> dict[str, object]:
    root = evaluation_root(material)
    if score_complete(material, run_id):
        return {"run_id": run_id, "state": "scored"}

    active_zero = basis_se.submitted_job(material, run_id, "zero")
    active_perturbations = basis_se.submitted_job(material, run_id, "perturbations")
    if active_zero or active_perturbations:
        return {
            "run_id": run_id,
            "state": "active",
            "zero_job": active_zero,
            "perturbations_job": active_perturbations,
        }

    zero_complete = basis_se.complete_outputs(material, run_id, "zero")
    perturb_complete = basis_se.complete_outputs(material, run_id, "perturbations")
    if perturb_complete and not zero_complete:
        raise RuntimeError(f"Perturbation outputs exist without complete zero outputs for {run_id}")

    archived: list[str] = []
    if not zero_complete:
        archived_path = archive_incomplete(material, run_id, "zero")
        if archived_path:
            archived.append(str(archived_path))
        zero_job = basis_se.submit_infer(material, run_id, "zero")
    else:
        zero_job = None

    if perturb_complete:
        controller = submit_controller(material, run_id, "score", TOOLS / "after_pilot_perturb.sh")
        return {"run_id": run_id, "state": "score-submitted", "zero_job": zero_job, "controller_job": controller, "archived": archived}

    archived_path = archive_incomplete(material, run_id, "perturbations")
    if archived_path:
        archived.append(str(archived_path))
    dependency = f"afterok:{zero_job}" if zero_job else None
    controller = submit_controller(material, run_id, "zero-gate", TOOLS / "after_pilot_zero.sh", dependency)
    return {"run_id": run_id, "state": "pipeline-submitted", "zero_job": zero_job, "controller_job": controller, "archived": archived}


def job_manifest_path(material: str) -> Path:
    return evaluation_root(material) / "eligible-se-jobs.json"


def submit(material: str) -> None:
    runs, groups = selected_runs(material)
    jobs = [schedule_run(material, row["run_id"]) for row in runs]
    document = {
        "metric_version": METRIC_VERSION,
        "accuracy_tolerance": ACCURACY_TOLERANCE,
        "groups": [
            {**group, "runs": [row["run_id"] for row in group["runs"]]}  # type: ignore[index]
            for group in groups
        ],
        "jobs": jobs,
    }
    basis_se.atomic_json(job_manifest_path(material), document)


def report(material: str) -> None:
    runs, groups = selected_runs(material)
    complete_runs = []
    for row in runs:
        run_id = row["run_id"]
        if not basis_se.complete_outputs(material, run_id, "zero") or not basis_se.complete_outputs(material, run_id, "perturbations"):
            continue
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id, "--accuracy-gate", str(ACCURACY_TOLERANCE)], check=True)
        complete_runs.append(row)

    with (evaluation_root(material) / "results.csv").open(newline="", encoding="utf-8") as source:
        results = {row["model_id"]: row for row in csv.DictReader(source)}
    rows = rank_rows([results[row["run_id"]] for row in complete_runs], {row["run_id"] for row in complete_runs})
    basis_se.atomic_csv(evaluation_root(material) / "eligible-se-results.csv", list(RESULT_FIELDS), rows)
    document = json.loads(job_manifest_path(material).read_text(encoding="utf-8")) if job_manifest_path(material).is_file() else {}
    document.update({"groups": [{**group, "runs": [row["run_id"] for row in group["runs"]]} for group in groups], "report_status": "done" if len(complete_runs) == len(runs) else "partial", "reported_runs": [row["run_id"] for row in complete_runs]})  # type: ignore[index]
    basis_se.atomic_json(job_manifest_path(material), document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("command", choices=("submit", "report"))
    args = parser.parse_args()
    if args.command == "submit":
        submit(args.material)
    else:
        report(args.material)


if __name__ == "__main__":
    main()
