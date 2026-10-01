#!/share/lws/environments/deeph/bin/python
"""Stage SE only for basis points passing the material 10% MAE gate."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import basis
from ranking import rank_rows


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
TOOLS = Path(os.environ.get("XDEEPH_TOOLS_ROOT", "/share/lws/projects/xdeeph/code/smoothness-v3"))
PYTHON = Path("/share/lws/environments/deeph/bin/python")


def evaluation_root(material: str) -> Path:
    configured = os.environ.get("SMOOTHNESS_EVALUATION_ROOT")
    if configured:
        return Path(configured)
    return ROOT / material / "evaluations-v3" / "magnetic-smoothness"


def atomic_json(path: Path, value: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    Path(temporary).replace(path)


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(temporary).replace(path)


def manifest(material: str) -> dict:
    return json.loads((evaluation_root(material) / "basis-manifest.json").read_text(encoding="utf-8"))


def paired_checkpoint(material: str, run_id: str) -> bool:
    models = sorted((ROOT / material / "runs-v3" / run_id / "outputs").glob("*/model"), key=lambda item: item.stat().st_mtime_ns)
    if not models:
        return False
    model = models[-1]
    params = {path.name for path in (model / "params" / "best.pytree").glob("epoch_*")}
    states = {path.name for path in (model / "states" / "best.pytree").glob("epoch_*")}
    return bool(params & states)


def candidates(material: str) -> list[dict]:
    basis.refresh(material)
    rows = {row["run_id"]: row for row in basis.read_rows(material)}
    document = manifest(material)
    points = document["points"]
    missing = [point["run_id"] for point in points if point["run_id"] not in rows]
    unfinished = [
        point["run_id"] for point in points
        if point["run_id"] in rows and rows[point["run_id"]]["status"] not in {"done", "unsupported", "failed"}
    ]
    if missing or unfinished:
        raise RuntimeError(f"Basis points are not ready: missing={missing}, unfinished={unfinished}")
    completed = [point for point in points if rows[point["run_id"]]["status"] == "done" and rows[point["run_id"]]["val_mae"]]
    if not completed:
        raise RuntimeError("No completed basis point is available for the accuracy gate")
    best = min(float(rows[point["run_id"]]["val_mae"]) for point in completed)
    selected = []
    for point in completed:
        row = rows[point["run_id"]]
        if float(row["val_mae"]) <= 1.10 * best:
            if not paired_checkpoint(material, point["run_id"]):
                raise RuntimeError(f"No matching best params/state checkpoint for {point['run_id']}")
            selected.append(point)
    document["best_val_mae"] = best
    document["accuracy_gate_value"] = 1.10 * best
    document["se_candidates"] = selected
    atomic_json(evaluation_root(material) / "basis-manifest.json", document)
    return selected


def submit(script: Path, *arguments: str, dependency: str | None = None) -> str:
    material = arguments[0] if arguments and arguments[0] in {"CrI3", "NiBr2"} else "unknown"
    label = script.stem.removeprefix("after_").replace("_", "-")
    command = ["sbatch", "--parsable", f"--job-name=xDeepH-v3-smoothness-{material}-{label}"]
    if dependency:
        command.append(f"--dependency={dependency}")
    command.extend((str(script), *arguments))
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return result.stdout.strip().split(";", 1)[0]


def submitted_job(material: str, run_id: str, profile: str) -> str | None:
    name = f"xDeepH-v3-smoothness-{material}-{run_id}-{profile}"
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, job_name = line.split("|", 1)
        if job_name == name:
            return job_id
    return None


def complete_outputs(material: str, run_id: str, profile: str) -> bool:
    root = evaluation_root(material) / "jobs" / run_id / profile / "outputs"
    if not root.exists():
        return False
    profile_data = json.loads((evaluation_root(material) / "manifest.json").read_text(encoding="utf-8"))["profiles"][profile]
    expected = {str(record["state_id"]) for record in profile_data["records"]}
    found = [path for path in root.rglob("hamiltonian_pred.h5") if path.parent.name in expected]
    return len(found) == len(expected) and {path.parent.name for path in found} == expected


def submit_infer(material: str, run_id: str, profile: str) -> str | None:
    destination = evaluation_root(material) / "jobs" / run_id / profile
    if destination.exists():
        job_id = submitted_job(material, run_id, profile)
        if job_id:
            return job_id
        if complete_outputs(material, run_id, profile):
            return None
        raise RuntimeError(f"Existing incomplete inference directory for {run_id}/{profile}: {destination}")
    response = subprocess.run([str(PYTHON), str(TOOLS / "infer.py"), material, run_id, profile, "--submit"], text=True, capture_output=True, check=True)
    match = re.search(r"(\d+)\s*$", response.stdout)
    if not match:
        raise RuntimeError(f"Unexpected infer submission output: {response.stdout!r}")
    return match.group(1)


def job_manifest_path(material: str) -> Path:
    return evaluation_root(material) / "basis-se-jobs.json"


def controller_script(name: str) -> Path:
    return TOOLS / name


def submit_zero(material: str) -> None:
    points = candidates(material)
    zero = {point["run_id"]: submit_infer(material, point["run_id"], "zero") for point in points}
    waiting = [job_id for job_id in zero.values() if job_id]
    controller = submit(controller_script("after_basis_zero.sh"), material, dependency="afterok:" + ":".join(waiting) if waiting else None)
    atomic_json(job_manifest_path(material), {"zero": zero, "after_zero": controller, "perturbations": {}, "after_perturb": None})


def submit_perturb(material: str) -> None:
    jobs = json.loads(job_manifest_path(material).read_text(encoding="utf-8"))
    if jobs["perturbations"]:
        raise RuntimeError("Perturbation jobs were already submitted")
    points = candidates(material)
    perturbations = {point["run_id"]: submit_infer(material, point["run_id"], "perturbations") for point in points}
    waiting = [job_id for job_id in perturbations.values() if job_id]
    controller = submit(controller_script("after_basis_perturb.sh"), material, dependency="afterok:" + ":".join(waiting) if waiting else None)
    jobs["perturbations"], jobs["after_perturb"] = perturbations, controller
    atomic_json(job_manifest_path(material), jobs)


def record_zero_then_submit_perturb(material: str) -> None:
    """Persist zero-input consistency before releasing perturbation inference."""
    points = candidates(material)
    for point in points:
        run_id = point["run_id"]
        if not complete_outputs(material, run_id, "zero"):
            raise RuntimeError(f"Incomplete zero inference outputs for {run_id}")
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id, "--zero-only"], check=True)
    submit_perturb(material)


def report(material: str) -> None:
    jobs = json.loads(job_manifest_path(material).read_text(encoding="utf-8"))
    points = candidates(material)
    for point in points:
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, point["run_id"], "--accuracy-gate", "0.10"], check=True)
    with (evaluation_root(material) / "results.csv").open(newline="", encoding="utf-8") as source:
        results = {row["model_id"]: row for row in csv.DictReader(source)}
    run_rows = {row["run_id"]: row for row in basis.read_rows(material)}
    rows = []
    for point in manifest(material)["points"]:
        run_id = point["run_id"]
        result = results.get(run_id, {})
        run_status = run_rows[run_id]["status"]
        status = result.get("status", "outside_accuracy_gate") if run_status == "done" else run_status
        rows.append({
            "label": str(point["label"]), "run_id": run_id, "basis_type": str(point["basis_type"]),
            "basis_num": str(point["basis_num"]), "basis_c": str(point["c"]), "multiplier": str(point["multiplier"]),
            "default_control": str(point["default_control"]).lower(), "val_mae": result.get("val_mae", run_rows[run_id].get("val_mae", "")),
            "best_step": run_rows[run_id].get("best_step", ""),
            "se_full": result.get("se_full", ""), "se_onsite": result.get("se_onsite", ""),
            "se_nearest": result.get("se_nearest", ""),
            "se_radial": result.get("se_radial", ""), "se_tangent": result.get("se_tangent", ""),
            "unreliable_points": result.get("unreliable_points", ""),
            "metric_version": result.get("metric_version", ""),
            "status": status,
        })
    rows = rank_rows(rows, {point["run_id"] for point in points})
    atomic_csv(evaluation_root(material) / "basis-tradeoff.csv", list(rows[0]), rows)
    jobs["report_status"] = "done"
    atomic_json(job_manifest_path(material), jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("command", choices=("submit-zero", "record-zero", "submit-perturb", "score"))
    args = parser.parse_args()
    if args.command == "submit-zero":
        submit_zero(args.material)
    elif args.command == "record-zero":
        record_zero_then_submit_perturb(args.material)
    elif args.command == "submit-perturb":
        submit_perturb(args.material)
    else:
        report(args.material)


if __name__ == "__main__":
    main()
