#!/share/lws/environments/deeph/bin/python
"""Shared-disk controller for complete magnetic smoothness experiments.

Every mutable artifact belongs to an experiment root under /share.  Training
trees and the legacy /home run index are read-only inputs only.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


PYTHON = Path("/share/lws/environments/deeph/bin/python")
TOOLS = Path(__file__).resolve().parent
SNR_THRESHOLD = 10.0
TANGENT_DIRECTIONS = {"tangent_1", "tangent_2"}


def env(root: Path, *, long: bool = False) -> dict[str, str]:
    value = os.environ.copy()
    value.update({
        "SMOOTHNESS_EVALUATION_ROOT": str(root),
        "SMOOTHNESS_SKIP_INDEX_REFRESH": "1",
        "PYTHONPATH": str(TOOLS),
    })
    if long:
        value["SMOOTHNESS_SKIP_ACCURACY_GATE"] = "1"
    return value


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    Path(temporary).replace(path)


def rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def complete_outputs(root: Path, run_id: str, profile: str, structure_id: str | None = None) -> bool:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = manifest["profiles"][profile]["records"]
    if structure_id is not None:
        records = [row for row in records if str(row["source_id"]) == str(structure_id)]
    expected = {str(row["state_id"]) for row in records}
    found = {
        path.parent.name
        for path in (root / "jobs" / run_id / profile / "outputs").rglob("hamiltonian_pred.h5")
        if path.parent.name in expected
    }
    return bool(expected) and found == expected


def submit_controller(root: Path, material: str, run_id: str, stage: str, dependency: str | None = None) -> str:
    logs = root / "controller-logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        # Slurm on papp limits job names to 40 characters.
        "sbatch", "--parsable", f"--job-name=sm-{material}-{run_id}-{stage}",
        "--partition=gpu", "--gres=gpu:1", "--time=02:00:00",
        f"--chdir={root}",
        f"--output={logs}/%x-%j.out", f"--error={logs}/%x-%j.err",
        f"--export=ALL,SMOOTHNESS_EVALUATION_ROOT={root},SMOOTHNESS_SKIP_INDEX_REFRESH=1,PYTHONPATH={TOOLS}",
    ]
    node = os.environ.get("SMOOTHNESS_NODELIST")
    if node:
        command.append(f"--nodelist={node}")
    if dependency:
        command.append(f"--dependency={dependency}")
    wrapped = shlex.join((str(PYTHON), str(TOOLS / "share_smoothness.py"), "controller", material, run_id, stage, "--root", str(root)))
    command.append(f"--wrap=exec {wrapped}")
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return result.stdout.strip().split(";", 1)[0]


def create_expected(root: Path, material: str, run_ids: list[str], category: str, snr_gate: bool, long: bool) -> None:
    path = root / "expected-models.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != {"material": material, "run_ids": run_ids, "category": category, "snr_gate": snr_gate, "long": long}:
            raise RuntimeError(f"Experiment scope already exists and differs: {path}")
        return
    atomic_json(path, {"material": material, "run_ids": run_ids, "category": category, "snr_gate": snr_gate, "long": long})


def infer_submit(root: Path, material: str, run_id: str, profile: str, long: bool,
                 structure_id: str | None = None) -> str:
    command = [str(PYTHON), str(TOOLS / "infer.py"), material, run_id, profile]
    if structure_id is not None:
        command.extend(("--structure-id", str(structure_id)))
    command.append("--submit")
    result = subprocess.run(command, env=env(root, long=long), text=True, capture_output=True, check=True)
    return result.stdout.strip().splitlines()[-1]


def active_infer_job(material: str, run_id: str, profile: str, structure_id: str | None = None) -> str | None:
    suffix = f"-{str(structure_id)[-12:]}" if structure_id is not None else ""
    name = f"xDeepH-v3-smoothness-{material}-{run_id}-{profile}{suffix}"
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, job_name = line.split("|", 1)
        if job_name == name:
            return job_id
    return None


def submit(root: Path, material: str, run_ids: list[str], category: str, snr_gate: bool, long: bool, train_dependencies: dict[str, str]) -> None:
    create_expected(root, material, run_ids, category, snr_gate, long)
    submitted: dict[str, dict[str, str]] = {}
    for run_id in run_ids:
        if complete_outputs(root, run_id, "perturbations"):
            submitted[run_id] = {"state": "legacy-complete", "score": submit_controller(root, material, run_id, "score")}
            continue
        if complete_outputs(root, run_id, "zero"):
            submitted[run_id] = {"state": "legacy-zero-complete", "zero": submit_controller(root, material, run_id, "zero")}
            continue
        state_path = root / "jobs" / run_id / "streaming-state.json"
        if state_path.is_file() and json.loads(state_path.read_text(encoding="utf-8")).get("status") == "complete":
            submitted[run_id] = {"state": "already-complete"}
            continue
        if run_id in train_dependencies:
            # Inference itself must wait for the long checkpoint to be final.
            # Re-submit it with the train dependency instead of using an early model.
            raise RuntimeError("train dependency requires --defer-infer; infer job was unexpectedly submitted")
        start_job = submit_controller(root, material, run_id, "start")
        submitted[run_id] = {"state": "stream-submitted", "start_controller": start_job}
    atomic_json(root / "pipeline-jobs.json", submitted)


def defer_submit(root: Path, material: str, run_ids: list[str], category: str, snr_gate: bool, dependencies: dict[str, str]) -> None:
    """Attach long-run evaluations before their checkpoints are complete."""
    create_expected(root, material, run_ids, category, snr_gate, True)
    submitted: dict[str, dict[str, str]] = {}
    for run_id in run_ids:
        job = submit_controller(root, material, run_id, "start", f"afterok:{dependencies[run_id]}")
        submitted[run_id] = {"state": "waiting-for-train", "train_job": dependencies[run_id], "start_controller": job}
    atomic_json(root / "pipeline-jobs.json", submitted)


def start(root: Path, material: str, run_id: str, long: bool) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    import score
    state = score.load_streaming_state(root, run_id, manifest)
    structures = state["structures"]
    if state.get("status") == "complete":
        return
    current = structures[len(state.get("processed_structures", []))]
    if complete_outputs(root, run_id, "perturbations", current):
        submit_controller(root, material, run_id, "stream-perturb")
        return
    if complete_outputs(root, run_id, "zero", current):
        submit_controller(root, material, run_id, "stream-zero")
        return
    zero_job = infer_submit(root, material, run_id, "zero", long, current)
    submit_controller(root, material, run_id, "stream-zero", f"afterok:{zero_job}")


def _stream_zero(root: Path, material: str, run_id: str, long: bool) -> None:
    import score
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    state = score.load_streaming_state(root, run_id, manifest)
    current = state["structures"][len(state.get("processed_structures", []))]
    if not complete_outputs(root, run_id, "zero", current):
        raise RuntimeError(f"Incomplete zero outputs for {run_id}/{current}")
    subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id,
                    "--zero-structure", str(current)], env=env(root, long=long), check=True)
    perturb_job = infer_submit(root, material, run_id, "perturbations", long, current)
    submit_controller(root, material, run_id, "stream-perturb", f"afterok:{perturb_job}")


def _stream_perturb(root: Path, material: str, run_id: str, long: bool) -> None:
    import score
    import infer
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    state = score.load_streaming_state(root, run_id, manifest)
    current = state["structures"][len(state.get("processed_structures", []))]
    if not complete_outputs(root, run_id, "perturbations", current):
        raise RuntimeError(f"Incomplete perturbation outputs for {run_id}/{current}")
    subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id,
                    "--structure", str(current)], env=env(root, long=long), check=True)
    zero_records = [row for row in manifest["profiles"]["zero"]["records"] if str(row["source_id"]) == str(current)]
    perturb_records = [row for row in manifest["profiles"]["perturbations"]["records"] if str(row["source_id"]) == str(current)]
    score.cleanup_structure_outputs(root, run_id, "zero", [str(row["state_id"]) for row in zero_records])
    score.cleanup_structure_outputs(root, run_id, "perturbations", [str(row["state_id"]) for row in perturb_records])
    import re
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(current))
    infer.cleanup_structure_cache(root / "jobs" / run_id / "zero" / f"structure-{slug}")
    infer.cleanup_structure_cache(root / "jobs" / run_id / "perturbations" / f"structure-{slug}")
    state = score.load_streaming_state(root, run_id, manifest)
    if len(state["processed_structures"]) < len(state["structures"]):
        next_structure = state["structures"][len(state["processed_structures"])]
        zero_job = infer_submit(root, material, run_id, "zero", long, next_structure)
        submit_controller(root, material, run_id, "stream-zero", f"afterok:{zero_job}")
    else:
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id,
                        "--finalize"], env=env(root, long=long), check=True)
        run_ids = json.loads((root / "expected-models.json").read_text(encoding="utf-8"))["run_ids"]
        if len(score_rows(root, run_ids)) == len(run_ids):
            report(root)


def score_rows(root: Path, run_ids: list[str]) -> list[dict[str, str]]:
    all_rows = {row.get("model_id", ""): row for row in rows(root / "results.csv")}
    return [all_rows[run_id] for run_id in run_ids if run_id in all_rows]


def tangent_reliability(root: Path, run_id: str) -> tuple[int, int]:
    points = [
        row for row in rows(root / "metrics-detail.csv")
        if row.get("model_id") == run_id and row.get("partition") == "full_canonical"
        and row.get("direction") in TANGENT_DIRECTIONS
    ]
    return sum(row.get("reliable") == "true" for row in points), len(points)


def directional_diagnostics(root: Path, run_id: str) -> dict[str, str]:
    points = [
        row for row in rows(root / "metrics-detail.csv")
        if row.get("model_id") == run_id and row.get("partition") == "full_canonical"
    ]
    tangent = [row for row in points if row.get("direction") in TANGENT_DIRECTIONS]
    radial = [row for row in points if row.get("direction") == "radial"]
    response = [float(row["response_norm"]) for row in radial]
    snr = [float(row["snr"]) for row in radial]
    unreliable_tangent = sum(row.get("reliable") != "true" for row in tangent)
    unreliable_radial = sum(row.get("reliable") != "true" for row in radial)
    return {
        "tangent_reliable_points": str(len(tangent) - unreliable_tangent),
        "tangent_points": str(len(tangent)),
        "radial_reliable_points": str(len(radial) - unreliable_radial),
        "radial_points": str(len(radial)),
        "unreliable_tangent_points": str(unreliable_tangent),
        "unreliable_radial_points": str(unreliable_radial),
        "radial_response_norm_median": f"{statistics.median(response):.9e}" if response else "",
        "radial_response_norm_min": f"{min(response):.9e}" if response else "",
        "radial_snr_median": f"{statistics.median(snr):.9e}" if snr else "",
        "radial_snr_min": f"{min(snr):.9e}" if snr else "",
        "radial_sensitivity_status": "noise_limited" if unreliable_radial else "reliable",
    }


def report(root: Path) -> None:
    expected = json.loads((root / "expected-models.json").read_text(encoding="utf-8"))
    material, run_ids = expected["material"], expected["run_ids"]
    long = bool(expected["long"])
    existing = {row.get("model_id", ""): row for row in rows(root / "results.csv")}
    completed = []
    for run_id in run_ids:
        state_path = root / "jobs" / run_id / "streaming-state.json"
        stream_complete = state_path.is_file() and json.loads(state_path.read_text(encoding="utf-8")).get("status") == "complete"
        legacy_complete = complete_outputs(root, run_id, "zero") and complete_outputs(root, run_id, "perturbations")
        if not (stream_complete or legacy_complete):
            continue
        result = existing.get(run_id, {})
        if result.get("status") != "done":
            command = [str(PYTHON), str(TOOLS / "score.py"), material, run_id]
            if stream_complete:
                command.append("--finalize")
            subprocess.run(command, env=env(root, long=long), check=True)
        completed.append(run_id)
    result_rows = score_rows(root, run_ids)
    ranked: list[dict[str, str]] = []
    for row in result_rows:
        diagnostics = directional_diagnostics(root, row["model_id"])
        reliable = int(diagnostics["tangent_reliable_points"])
        total = int(diagnostics["tangent_points"])
        qualified = (not expected["snr_gate"]) or reliable >= 7
        ranked.append({**row, **diagnostics, "ranking_eligible": str(qualified).lower()})
    ranked.sort(key=lambda row: (row["ranking_eligible"] != "true", float(row["se_tangent"]), row["model_id"]))
    for index, row in enumerate(ranked, start=1):
        row["rank"] = str(index) if row["ranking_eligible"] == "true" else ""
    fields = list(ranked[0]) if ranked else ["model_id", "ranking_eligible", "rank"]
    with (root / "smoothness-ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ranked)
    summary = {
        "material": material, "category": expected["category"], "long": long,
        "expected_models": run_ids, "completed_models": completed,
        "status": "done" if len(completed) == len(run_ids) else "partial",
        "snr_gate": expected["snr_gate"], "snr_threshold": SNR_THRESHOLD,
        "ranking": ranked,
    }
    atomic_json(root / "smoothness-summary.json", summary)
    lines = [f"# {material} smoothness report", "", f"Group: {expected['category']}", "", f"Completion: {len(completed)}/{len(run_ids)}"]
    if expected["snr_gate"]:
        lines.extend(["", "Ranking requires at least 7/8 full-canonical tangent points with SNR >= 10."])
    lines.extend(["", "Ranking uses tangent SNR only; radial low SNR indicates low magnitude sensitivity and is not a tangent smoothness failure.", "", "| Rank | Model | SE_tangent | Tangent SNR points | Radial sensitivity | Eligible |", "|---:|---|---:|---:|---|---|"])
    lines.extend(f"| {row['rank'] or '-'} | {row['model_id']} | {row['se_tangent']} | {row['tangent_reliable_points']}/{row['tangent_points']} | {row['radial_sensitivity_status']} | {row['ranking_eligible']} |" for row in ranked)
    (root / "smoothness-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def controller(root: Path, material: str, run_id: str, stage: str) -> None:
    expected = json.loads((root / "expected-models.json").read_text(encoding="utf-8"))
    long = bool(expected["long"])
    if stage == "start":
        start(root, material, run_id, long)
        return
    if stage == "zero":
        if not complete_outputs(root, run_id, "zero"):
            raise RuntimeError(f"Incomplete zero outputs for {run_id}")
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id, "--zero-only"], env=env(root, long=long), check=True)
        perturb_job = infer_submit(root, material, run_id, "perturbations", long)
        submit_controller(root, material, run_id, "score", f"afterok:{perturb_job}")
        return
    if stage == "stream-zero":
        _stream_zero(root, material, run_id, long)
        return
    if stage == "stream-perturb":
        _stream_perturb(root, material, run_id, long)
        return
    if stage == "score":
        if not complete_outputs(root, run_id, "perturbations"):
            raise RuntimeError(f"Incomplete perturbation outputs for {run_id}")
        subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id], env=env(root, long=long), check=True)
        if len(score_rows(root, expected["run_ids"])) == len(expected["run_ids"]):
            report(root)
        return
    raise ValueError(f"Unknown controller stage: {stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    submit_parser = sub.add_parser("submit")
    submit_parser.add_argument("material", choices=("CrI3", "NiBr2"))
    submit_parser.add_argument("run_ids", nargs="+")
    submit_parser.add_argument("--root", type=Path, required=True)
    submit_parser.add_argument("--category", required=True)
    submit_parser.add_argument("--snr-gate", action="store_true")
    submit_parser.add_argument("--long", action="store_true")
    init_parser = sub.add_parser("init")
    init_parser.add_argument("material", choices=("CrI3", "NiBr2"))
    init_parser.add_argument("run_ids", nargs="+")
    init_parser.add_argument("--root", type=Path, required=True)
    init_parser.add_argument("--category", required=True)
    init_parser.add_argument("--snr-gate", action="store_true")
    init_parser.add_argument("--long", action="store_true")
    defer_parser = sub.add_parser("defer-long")
    defer_parser.add_argument("material", choices=("CrI3", "NiBr2"))
    defer_parser.add_argument("--root", type=Path, required=True)
    defer_parser.add_argument("--category", required=True)
    defer_parser.add_argument("--job", action="append", required=True, metavar="RUN_ID=SLURM_JOB_ID")
    controller_parser = sub.add_parser("controller")
    controller_parser.add_argument("material", choices=("CrI3", "NiBr2"))
    controller_parser.add_argument("run_id")
    controller_parser.add_argument("stage", choices=("start", "zero", "score", "stream-zero", "stream-perturb"))
    controller_parser.add_argument("--root", type=Path, required=True)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "submit":
        submit(args.root, args.material, args.run_ids, args.category, args.snr_gate, args.long, {})
    elif args.command == "init":
        create_expected(args.root, args.material, args.run_ids, args.category, args.snr_gate, args.long)
    elif args.command == "defer-long":
        dependencies = dict(value.split("=", 1) for value in args.job)
        defer_submit(args.root, args.material, list(dependencies), args.category, args.material == "NiBr2", dependencies)
    elif args.command == "controller":
        controller(args.root, args.material, args.run_id, args.stage)
    else:
        report(args.root)


if __name__ == "__main__":
    main()
