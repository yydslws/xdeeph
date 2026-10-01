#!/share/lws/environments/deeph/bin/python
"""Refresh v3 short-run indices and prepare the staged basis sweep."""

from __future__ import annotations

import os

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
RUNTIME_ID = "e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1"
BACKBONES = {
    "CrI3": ("baseline", "irreps-wide", "irreps-medium-wide", "blocks-5", "batch-4", "wide-blocks-5", "wide-batch-4"),
    "NiBr2": ("baseline", "irreps-wide", "blocks-2", "irreps-add-l6", "irreps-add-l6-4", "dropout-0p05", "wide-lr-2p5e-4"),
}
FIELDS = ("run_id", "material", "backbone_run", "basis_type", "basis_num", "lr", "batch_size", "num_blocks", "net_irreps", "muon_beta", "warmup_steps", "decay_steps", "budget", "seed", "val_mae", "best_step", "stage", "status", "job_id", "runtime_id")
VAL_RE = re.compile(r"Epoch\s+(\d+).*?Val-Loss\s+([0-9.eE+-]+)")
STEPS_RE = re.compile(r"About\s+`?(\d+)`?\s+steps per epoch")


def root(material: str) -> Path:
    return ROOT / material


def run_dir(material: str, run_id: str) -> Path:
    return root(material) / "runs-v3" / run_id


def read_rows(material: str) -> list[dict[str, str]]:
    with (root(material) / "runs-v3.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(material: str, rows: list[dict[str, str]]) -> None:
    path = root(material) / "runs-v3.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
    temp.replace(path)


def values(config_path: Path) -> dict[str, str]:
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    advanced = config["model"]["advanced"]
    scheduler = config["process"]["train"]["scheduler"]
    return {
        "lr": str(config["process"]["train"]["optimizer"]["init_learning_rate"]),
        "batch_size": str(config["data"]["dataloader"]["batch_size"]),
        "num_blocks": str(advanced["num_blocks"]), "net_irreps": str(advanced["net_irreps"]),
        "muon_beta": str(config["process"]["train"]["optimizer"]["muon_beta"]),
        "warmup_steps": str(scheduler["wcd_warmup_steps"]), "decay_steps": str(scheduler["wcd_decay_steps"]),
        "budget": str(scheduler["wcd_decay_steps"]), "seed": str(config["system"]["random_seed"]),
        "basis_type": str(advanced.get("basis_type", "gaussian")), "basis_num": str(advanced.get("basis_num", 0)),
    }


def state(job_id: str) -> str | None:
    if not job_id:
        return None
    output = subprocess.run(["sacct", "-j", job_id, "--format=State", "--noheader", "--parsable2"], text=True, capture_output=True).stdout
    current = output.splitlines()[0].split("|")[0] if output.strip() else ""
    if current.startswith("COMPLETED"):
        return "done"
    if current.startswith("RUNNING"):
        return "running"
    if current.startswith("PENDING"):
        return "pending"
    if current.startswith(("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY")):
        return "failed"
    return None


def result(directory: Path) -> tuple[float, int] | None:
    logs = sorted(directory.glob("outputs/*/deepx.log"), key=lambda path: path.stat().st_mtime_ns)
    if not logs:
        return None
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    steps = STEPS_RE.search(text)
    matches = [(int(epoch), float(loss)) for epoch, loss in VAL_RE.findall(text)]
    if not steps or not matches:
        return None
    epoch, loss = min(matches, key=lambda item: item[1])
    return loss, epoch * int(steps.group(1))


def refresh(material: str) -> None:
    rows = read_rows(material)
    for row in rows:
        directory = run_dir(material, row["run_id"])
        if not directory.exists():
            continue
        row.update(values(directory / "config.toml"))
        row["material"] = material
        row["runtime_id"] = RUNTIME_ID
        row["stage"] = row.get("stage") or "backbone"
        job_state = state(row.get("job_id", ""))
        if job_state:
            row["status"] = job_state
        parsed = result(directory)
        if parsed and row.get("status") == "done":
            row["val_mae"] = f"{parsed[0]:.9e}"
            row["best_step"] = str(parsed[1])
    write_rows(material, rows)


def complexity(row: dict[str, str]) -> int:
    terms = re.findall(r"(\d+)x(\d+)[eo]", row["net_irreps"])
    return int(row["num_blocks"]) * sum(int(n) * (2 * int(l) + 1) for n, l in terms)


def maximum_channels(net_irreps: str) -> int:
    channels = [int(number) for number, _ in re.findall(r"(\d+)x(\d+)[eo]", net_irreps)]
    if not channels:
        raise RuntimeError(f"Cannot determine maximum channels from {net_irreps!r}")
    return max(channels)


def basis_points(backbone: dict[str, str]) -> list[dict[str, object]]:
    """Return six retained runs plus the existing Gaussian-default control."""
    c = maximum_channels(backbone["net_irreps"])
    if c % 2:
        raise RuntimeError(f"basis C must be even for Bessel 0.5C, got {c}")
    return [
        {"run_id": backbone["run_id"], "label": "gaussian-c4-default", "basis_type": "gaussian", "basis_num": 0, "multiplier": 4.0, "default_control": True, "c": c},
        *[
            {"run_id": f"basis-gaussian-c{multiplier}", "label": f"gaussian-c{multiplier}", "basis_type": "gaussian", "basis_num": c * multiplier, "multiplier": float(multiplier), "default_control": False, "c": c}
            for multiplier in (2, 3, 6)
        ],
        *[
            {"run_id": f"basis-bessel-c{multiplier}", "label": f"bessel-c{multiplier}", "basis_type": "bessel", "basis_num": c * multiplier, "multiplier": float(multiplier), "default_control": False, "c": c}
            for multiplier in (2, 3, 4)
        ],
    ]


def choose(material: str) -> dict[str, str]:
    refresh(material)
    rows = {row["run_id"]: row for row in read_rows(material)}
    absent = [name for name in BACKBONES[material] if name not in rows]
    unfinished = [name for name in BACKBONES[material] if name in rows and (rows[name].get("status") != "done" or not rows[name].get("val_mae"))]
    if absent or unfinished:
        raise RuntimeError(f"Backbone selection not ready: missing={absent}, unfinished={unfinished}")
    candidates = [rows[name] for name in BACKBONES[material]]
    best = min(float(row["val_mae"]) for row in candidates)
    near = [row for row in candidates if float(row["val_mae"]) <= 1.01 * best]
    selected = min(near, key=lambda row: (complexity(row), row["run_id"]))
    payload = {
        "material": material,
        "selection_rule": "lowest validation MAE; within 1%, smallest irreps x blocks complexity",
        "best_val_mae": f"{best:.9e}",
        "backbone_run": selected["run_id"],
        "backbone_val_mae": selected["val_mae"],
        "backbone_complexity": complexity(selected),
        "basis_c": maximum_channels(selected["net_irreps"]),
        "points": basis_points(selected),
    }
    destination = root(material) / "evaluations-v3" / "magnetic-smoothness" / "backbone-selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return selected


def advanced_value(text: str, key: str, value: str) -> str:
    match = re.search(r"(\[model\.advanced\]\n)(.*?)(?=\n\[|\Z)", text, flags=re.DOTALL)
    if not match:
        raise RuntimeError("Missing [model.advanced]")
    body = match.group(2)
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    assignment = f"{key} = {value}"
    body = pattern.sub(assignment, body) if pattern.search(body) else assignment + "\n" + body
    return text[:match.start(2)] + body + text[match.end(2):]


def submit_text(material: str, run_id: str) -> str:
    directory = run_dir(material, run_id)
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-v3-{material}-{run_id}
#SBATCH --gres=gpu:1
#SBATCH -p gpu
#SBATCH --time=50:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir={directory}
#SBATCH --error={directory}/logs/slurm-%j.err
#SBATCH --output={directory}/logs/slurm-%j.out
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{directory}/outputs" "{directory}/logs"
{DEEPh} train "{directory}/config.toml" &
deeph_pid=$!
while kill -0 "$deeph_pid" 2>/dev/null; do
  for output_dir in "{directory}"/outputs/*; do
    [ -d "$output_dir" ] && [ -f "$output_dir/deepx.log" ] && [ ! -f "$output_dir/runtime.json" ] && cp "{directory}/runtime.json" "$output_dir/runtime.json"
  done
  sleep 2
done
wait "$deeph_pid"
'''


def submit_controller(material: str, job_ids: list[str]) -> str:
    logs = ROOT / "smoothness-v3" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    response = subprocess.run([
        "sbatch", "--parsable", f"--job-name=smth-{material}-basis-se", "--partition=gpu", "--gres=gpu:1",
        "--time=02:00:00", "--nodelist=qdd10nb24a10g1", f"--chdir={ROOT}",
        f"--output={logs}/basis-se-{material}-%j.out", f"--error={logs}/basis-se-{material}-%j.err",
        "--dependency=afterok:" + ":".join(job_ids), str(ROOT / "smoothness-v3" / "after_basis.sh"), material,
    ], text=True, capture_output=True, check=True)
    return response.stdout.strip().split(";", 1)[0]


def prepare(material: str, dry_run: bool, submit: bool) -> None:
    backbone = choose(material)
    source = run_dir(material, backbone["run_id"])
    template = (source / "config.toml").read_text(encoding="utf-8")
    rows = {row["run_id"]: row for row in read_rows(material)}
    points = basis_points(backbone)
    submitted: list[str] = []
    for point in points:
        if point["default_control"]:
            continue
        run_id = str(point["run_id"])
        basis_type, basis_num = str(point["basis_type"]), int(point["basis_num"])
        directory = run_dir(material, run_id)
        if directory.exists():
            raise FileExistsError(f"Refusing to overwrite {directory}")
        directory.mkdir(parents=True)
        (directory / "outputs").mkdir()
        (directory / "logs").mkdir()
        config = advanced_value(template, "basis_type", f'"{basis_type}"')
        config = advanced_value(config, "basis_num", str(basis_num))
        config = re.sub(r'(?m)^note\s*=\s*".*"$', f'note = "DeepH-pack v3 {material} {run_id}"', config, count=1)
        (directory / "config.toml").write_text(config, encoding="utf-8")
        shutil.copy2(source / "runtime.json", directory / "runtime.json")
        script = directory / "submit.sh"
        script.write_text(submit_text(material, run_id), encoding="utf-8")
        script.chmod(0o755)
        row = {"run_id": run_id, "material": material, "backbone_run": backbone["run_id"], **values(directory / "config.toml"), "stage": "basis-short", "status": "prepared", "runtime_id": RUNTIME_ID}
        if dry_run:
            check = subprocess.run([str(DEEPh), "train", "--dry-run", str(directory / "config.toml")], text=True, capture_output=True)
            (directory / "logs" / "dry-run.log").write_text(check.stdout + check.stderr, encoding="utf-8")
            row["status"] = "ready" if check.returncode == 0 else "unsupported"
        if submit and row["status"] in {"prepared", "ready"}:
            response = subprocess.run(["sbatch", str(script)], cwd=directory, text=True, capture_output=True, check=True)
            job = re.search(r"(\d+)$", response.stdout.strip())
            if not job:
                raise RuntimeError(f"Unexpected sbatch response: {response.stdout}")
            row["job_id"], row["status"] = job.group(1), "pending"
            submitted.append(row["job_id"])
        rows[run_id] = row
    write_rows(material, list(rows.values()))
    manifest = {
        "material": material,
        "backbone_run": backbone["run_id"],
        "basis_c": maximum_channels(backbone["net_irreps"]),
        "points": points,
        "accuracy_gate": 0.10,
        "budget": int(backbone["budget"]),
        "runtime_id": RUNTIME_ID,
    }
    destination = root(material) / "evaluations-v3" / "magnetic-smoothness" / "basis-manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if submit:
        if not submitted:
            raise RuntimeError("No basis configuration passed the DeepH dry-run")
        controller = submit_controller(material, submitted)
        manifest["se_controller_job_id"] = controller
        destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("refresh", "select-backbone", "prepare-basis"):
        command = sub.add_parser(name)
        command.add_argument("material", choices=tuple(BACKBONES))
    sub.choices["prepare-basis"].add_argument("--dry-run", action="store_true")
    sub.choices["prepare-basis"].add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.command == "refresh":
        refresh(args.material)
    elif args.command == "select-backbone":
        print(json.dumps(choose(args.material), indent=2))
    else:
        prepare(args.material, args.dry_run, args.submit)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, tomllib.TOMLDecodeError, subprocess.CalledProcessError) as error:
        print(f"v3 basis sweep manager failed: {error}", file=sys.stderr)
        raise SystemExit(1)
