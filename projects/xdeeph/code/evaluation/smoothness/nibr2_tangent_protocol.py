#!/usr/bin/env python3
"""Prepare, schedule, and assess the isolated NiBr2 tangent-window pilot."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
TOOLS = Path(os.environ.get("XDEEPH_TOOLS_ROOT", "/share/lws/projects/xdeeph/code/smoothness-v3"))
PYTHON = Path("/share/lws/environments/deeph/bin/python")
DEFAULT_ROOT = Path("/share/lws/projects/xdeeph/legacy/NiBr2/evaluations-v3/magnetic-smoothness-tangent-v2")
REFERENCE_MODEL = "wide-lr-2p5e-4"
WINDOWS = ((5.0, 10.0, 20.0), (10.0, 20.0, 30.0), (20.0, 40.0, 60.0))
SNR_THRESHOLD = 10.0
MIN_RELIABLE = 7


def env(root: Path) -> dict[str, str]:
    result = os.environ.copy()
    result["SMOOTHNESS_EVALUATION_ROOT"] = str(root)
    return result


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def window(index: int) -> tuple[float, ...]:
    try:
        return WINDOWS[index]
    except IndexError as error:
        raise ValueError(f"window index must be 0..{len(WINDOWS) - 1}") from error


def prepare(root: Path, index: int) -> None:
    if (root / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing protocol root: {root}")
    angles = ",".join(f"{value:g}" for value in window(index))
    command = [
        str(PYTHON), str(TOOLS / "inputs.py"), "NiBr2",
        "--evaluation-root", str(root),
        "--tangent-angles-deg", angles,
        "--pilot-reference-model", REFERENCE_MODEL,
        "--pilot-window-index", str(index),
    ]
    subprocess.run(command, env=env(root), check=True)
    atomic_json(root / "protocol.json", {
        "material": "NiBr2",
        "reference_model": REFERENCE_MODEL,
        "windows_deg": [list(values) for values in WINDOWS],
        "active_window_index": index,
        "active_angles_deg": list(window(index)),
        "snr_threshold": SNR_THRESHOLD,
        "minimum_reliable_points": MIN_RELIABLE,
        "status": "prepared",
    })


def submit_pilot(root: Path) -> None:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") not in {"prepared", "failed"}:
        raise RuntimeError(f"Protocol is not ready for pilot submission: {protocol.get('status')}")
    zero_directory = root / "jobs" / REFERENCE_MODEL / "zero"
    if (zero_directory / "submit.sh").is_file():
        response = subprocess.run(
            ["sbatch", "--parsable", "--export", f"ALL,SMOOTHNESS_EVALUATION_ROOT={root}", str(zero_directory / "submit.sh")],
            env=env(root), text=True, capture_output=True, check=True,
        )
        zero_job = response.stdout.strip().split(";", 1)[0]
    else:
        response = subprocess.run(
            [str(PYTHON), str(TOOLS / "infer.py"), "NiBr2", REFERENCE_MODEL, "zero", "--submit"],
            env=env(root), text=True, capture_output=True, check=True,
        )
        zero_job = response.stdout.strip().splitlines()[-1]
    controller = ROOT / "smoothness-v3" / "after_nibr2_tangent_zero.sh"
    submitted = subprocess.run(
        ["sbatch", "--parsable", f"--export=ALL,SMOOTHNESS_EVALUATION_ROOT={root}", f"--dependency=afterok:{zero_job}", str(controller), REFERENCE_MODEL, str(root)],
        env=env(root), text=True, capture_output=True, check=True,
    ).stdout.strip().split(";", 1)[0]
    protocol.update({"status": "submitted", "zero_job": zero_job, "controller_job": submitted})
    atomic_json(root / "protocol.json", protocol)
    print(f"zero_job={zero_job} controller_job={submitted}")


def assess(root: Path) -> bool:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    details_path = root / "metrics-detail.csv"
    if not details_path.is_file():
        raise FileNotFoundError(details_path)
    rows = []
    with details_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("model_id") != REFERENCE_MODEL:
                continue
            if row.get("partition") != "full_canonical" or row.get("direction") not in {"tangent_1", "tangent_2"}:
                continue
            rows.append({"structure_id": row["structure_id"], "direction": row["direction"], "snr": float(row["snr"]), "reliable": float(row["snr"]) >= SNR_THRESHOLD})
    if len(rows) != 8:
        raise RuntimeError(f"Expected 8 tangent SNR rows, found {len(rows)}")
    reliable = sum(bool(row["reliable"]) for row in rows)
    passed = reliable >= MIN_RELIABLE
    result = {
        "reference_model": REFERENCE_MODEL,
        "window_index": protocol["active_window_index"],
        "angles_deg": protocol["active_angles_deg"],
        "snr_threshold": SNR_THRESHOLD,
        "tangent_rows": rows,
        "reliable_points": reliable,
        "required_points": MIN_RELIABLE,
        "passed": passed,
    }
    atomic_json(root / "pilot-status.json", result)
    protocol.update({"status": "passed" if passed else "failed", "reliable_points": reliable})
    atomic_json(root / "protocol.json", protocol)
    print(json.dumps(result, indent=2))
    return passed


def advance(root: Path) -> None:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "failed":
        raise RuntimeError(f"Cannot advance protocol with status {protocol.get('status')}")
    next_index = int(protocol["active_window_index"]) + 1
    if next_index >= len(WINDOWS):
        print("No larger tangent window remains")
        return
    next_root = root.parent / f"{root.name}-window-{next_index}"
    prepare(next_root, next_index)
    submit_pilot(next_root)


def finalize(root: Path) -> None:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "passed":
        raise RuntimeError("Final evaluation requires a passed pilot window")
    final_root = root.parent / "magnetic-smoothness-tangent-v2-final"
    if final_root.exists():
        raise FileExistsError(final_root)
    prepare(final_root, int(protocol["active_window_index"]))
    subprocess.run(
        [str(PYTHON), str(TOOLS / "eligible_se.py"), "NiBr2", "submit"],
        env=env(final_root), check=True,
    )
    protocol["final_root"] = str(final_root)
    protocol["status"] = "final-submitted"
    atomic_json(root / "protocol.json", protocol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit-pilot", "assess", "advance", "finalize"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--window-index", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.window_index)
    elif args.command == "submit-pilot":
        submit_pilot(args.root)
    elif args.command == "assess":
        raise SystemExit(0 if assess(args.root) else 2)
    elif args.command == "advance":
        advance(args.root)
    else:
        finalize(args.root)


if __name__ == "__main__":
    main()
