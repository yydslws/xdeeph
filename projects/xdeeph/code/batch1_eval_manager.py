#!/usr/bin/env python3
"""Prepare, submit, and refresh batch-size-one DeepH test evaluations."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
MATERIALS = ("CrI3", "NiBr2")
FIELDS = [
    "run_id",
    "source_output_dir",
    "checkpoint_steps",
    "test_mae_batch1",
    "status",
    "job_id",
    "result_dir",
    "error",
]


@dataclass
class Candidate:
    material: str
    run_id: str
    job_id: str
    run_dir: Path
    source_output: Path | None = None
    checkpoint_steps: str = ""
    error: str = ""


def command(*args: str) -> str:
    return subprocess.run(args, check=False, text=True, capture_output=True).stdout.strip()


def evaluation_root(material: str) -> Path:
    return ROOT / material / "evaluations" / "batch-1"


def evaluation_dir(material: str, run_id: str) -> Path:
    return evaluation_root(material) / run_id


def slurm_state(job_id: str) -> str:
    active = command("squeue", "-h", "-j", job_id, "-o", "%T")
    if active:
        return active.splitlines()[0].strip().upper()
    states = command(
        "sacct", "-X", "-j", job_id, "--format=State", "--noheader", "--parsable2"
    )
    return next((line.split("|", 1)[0].strip().upper() for line in states.splitlines() if line), "UNKNOWN")


def completed_source(run_dir: Path) -> tuple[Path | None, int | None]:
    choices: list[tuple[float, Path, int]] = []
    for output in (run_dir / "outputs").glob("*"):
        params = output / "model" / "params" / "best.pytree"
        states = output / "model" / "states" / "best.pytree"
        if not params.is_dir() or not states.is_dir():
            continue
        param_epochs = {path.name: path for path in params.glob("epoch_*")}
        state_epochs = {path.name: path for path in states.glob("epoch_*")}
        common = set(param_epochs) & set(state_epochs)
        valid = [param_epochs[name] for name in common if param_epochs[name].is_dir() and any(param_epochs[name].iterdir()) and any(state_epochs[name].iterdir())]
        if not valid:
            continue
        checkpoint = max(valid, key=lambda path: int(path.name.removeprefix("epoch_")))
        step_id = int(checkpoint.name.removeprefix("epoch_"))
        choices.append((output.stat().st_mtime, output, step_id))
    if not choices:
        return None, None
    _, output, checkpoint = max(choices)
    return output, checkpoint


def checkpoint_steps(source: Path, checkpoint_id: int) -> str:
    config_path = source / "model" / "train.toml"
    try:
        config = tomllib.loads(config_path.read_text())
        split = config["data"]["split"]
        batch = config["data"]["dataloader"]["batch_size"]
        train_size = split["train_size"]
        steps_per_pass = (train_size + batch - 1) // batch
        return str(checkpoint_id * steps_per_pass)
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return ""


def insert_vr_focus_size(config_text: str) -> str:
    marker = re.search(r"(?m)^\[model\.advanced\]\s*$", config_text)
    if not marker:
        raise ValueError("model.advanced table is missing")
    tail = config_text[marker.end() :]
    next_table = re.search(r"(?m)^\[.*\]\s*$", tail)
    at = marker.end() + (next_table.start() if next_table else len(tail))
    return config_text[:at].rstrip() + "\nvr_focus_size = 256\n\n" + config_text[at:].lstrip()


def ensure_vr_focus_size(config_text: str, value: int = 256) -> str:
    marker = re.search(r"(?m)^\[model\.advanced\]\s*$", config_text)
    if not marker:
        raise ValueError("model.advanced table is missing")
    tail = config_text[marker.end() :]
    next_table = re.search(r"(?m)^\[.*\]\s*$", tail)
    at = marker.end() + (next_table.start() if next_table else len(tail))
    advanced = config_text[marker.end() :at]
    if re.search(r"(?m)^\s*vr_focus_size\s*=", advanced):
        updated = re.sub(
            r"(?m)^(\s*vr_focus_size\s*=\s*).*$",
            rf"\g<1>{value}",
            advanced,
            count=1,
        )
        return config_text[:marker.end()] + updated + config_text[at:]
    return config_text[:at].rstrip() + f"\nvr_focus_size = {value}\n\n" + config_text[at:].lstrip()


def compatible_source(source: Path, evaluation_dir: Path) -> Path:
    source_config = source / "model" / "train.toml"
    source_data = tomllib.loads(source_config.read_text())
    advanced = source_data.get("model", {}).get("advanced", {})
    if "vr_focus_size" in advanced:
        return source

    destination = evaluation_dir / "source-compatible"
    if not destination.exists():
        shutil.copytree(source, destination, copy_function=os.link)
        private_config = destination / "model" / "train.toml"
        private_config.unlink()
        shutil.copy2(source_config, private_config)
        private_config.write_text(insert_vr_focus_size(private_config.read_text()))
    patched = tomllib.loads((destination / "model" / "train.toml").read_text())
    if patched["model"]["advanced"].get("vr_focus_size") != 256:
        raise ValueError("compatibility source has an invalid vr_focus_size")
    return destination


def evaluation_config(run_dir: Path, compatible: Path) -> str:
    config_path = run_dir / "config.toml"
    text = config_path.read_text()
    text = re.sub(r"(?m)^(\s*outputs_dir\s*=\s*).*$", r'\1"./outputs"', text, count=1)
    text = re.sub(r"(?m)^(\s*batch_size\s*=\s*).*$", r"\g<1>1", text, count=1)
    text = re.sub(r"(?m)^(\s*max_epoch\s*=\s*).*$", r"\g<1>0", text, count=1)
    text = re.sub(r"(?ms)^\[process\.train\.continued\]\n.*?(?=^\[|\Z)", "", text)
    source_data = tomllib.loads((compatible / "model" / "train.toml").read_text())
    source_vr_focus_size = source_data["model"]["advanced"]["vr_focus_size"]
    text = ensure_vr_focus_size(text, int(source_vr_focus_size))
    text = text.rstrip() + (
        "\n\n[process.train.continued]\n"
        "enable = true\n"
        "new_training_data = false\n"
        "new_optimizer = false\n"
        f'previous_output_dir = "{compatible}"\n'
        'load_model_type = "best"\n'
        "load_model_epoch = -1\n"
    )
    tomllib.loads(text)
    return text


def submit_script(candidate: Candidate, evaluation_dir: Path) -> str:
    logs = evaluation_dir / "logs"
    source_config = tomllib.loads((evaluation_dir / "config.toml").read_text())
    source = Path(source_config["process"]["train"]["continued"]["previous_output_dir"])
    params = source / "model" / "params" / "best.pytree"
    states = source / "model" / "states" / "best.pytree"
    checkpoints = sorted(
        (
            path
            for path in params.glob("epoch_*")
            if path.is_dir()
            and any(path.iterdir())
            and (states / path.name).is_dir()
            and any((states / path.name).iterdir())
        ),
        key=lambda path: int(path.name.removeprefix("epoch_")),
    )
    if not checkpoints:
        raise ValueError(f"no best parameter checkpoint in {params}")
    checkpoint = checkpoints[-1]
    state_checkpoint = states / checkpoint.name
    if not state_checkpoint.is_dir() or not any(state_checkpoint.iterdir()):
        raise ValueError(f"no matching best state checkpoint in {states}")
    return f"""#!/bin/bash
#SBATCH --job-name=xDeepH-{candidate.material}-{candidate.run_id}-test-b1
#SBATCH --gres=gpu:1
#SBATCH -p gpu
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir={evaluation_dir}
#SBATCH --error={logs}/slurm-%j.err
#SBATCH --output={logs}/slurm-%j.out

set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
source /home/lws/software/env/DeepH-pack/bin/activate

# DeepH's max_epoch=0 final-test path reloads best parameters from this new
# evaluation output, although it has already loaded the continued source.
# Supply a hard-linked, read-only source checkpoint only in the new output.
source_checkpoint={checkpoint}
source_state_checkpoint={state_checkpoint}
# The final-test code restores without Composite args. Keep only the parameter
# item it needs: copying source metrics makes Orbax require a second item arg.
seed_checkpoint() {{
    local destination="$1"
    local epoch_dir="$destination/{checkpoint.name}"
    local model_dir
    local state_destination
    model_dir=$(dirname "$(dirname "$destination")")
    state_destination="$model_dir/states/best.pytree"
    [ -d "$epoch_dir/default" ] && [ -d "$state_destination/{checkpoint.name}/default" ] && return
    mkdir -p "$epoch_dir"
    mkdir -p "$state_destination/{checkpoint.name}"
    [ -d "$epoch_dir/default" ] || cp -al "$source_checkpoint/default" "$epoch_dir/default"
    [ -f "$epoch_dir/_CHECKPOINT_METADATA" ] || cp -al "$source_checkpoint/_CHECKPOINT_METADATA" "$epoch_dir/_CHECKPOINT_METADATA"
    [ -d "$state_destination/{checkpoint.name}/default" ] || cp -al "$source_state_checkpoint/default" "$state_destination/{checkpoint.name}/default"
    [ -f "$state_destination/{checkpoint.name}/_CHECKPOINT_METADATA" ] || cp -al "$source_state_checkpoint/_CHECKPOINT_METADATA" "$state_destination/{checkpoint.name}/_CHECKPOINT_METADATA"
}}
# DeepH names its output directory with the current second. Its model
# initialization can take several minutes, so a one-shot pre-seed can miss
# the timestamp selected by DeepH. Keep a small moving window seeded before
# and during initialization; Orbax then sees the complete best checkpoint
# when it creates its manager. The loop only touches this evaluation output.
rm -f .batch1-seeder-stop
seed_loop() {{
    while [ ! -e .batch1-seeder-stop ]; do
        for offset in 0 1 2; do
            stamp=$(date -d "+$offset seconds" +%Y-%m-%d_%H-%M-%S)
            destination="outputs/$stamp/model/params/best.pytree"
            mkdir -p "$destination"
            seed_checkpoint "$destination" 2>/dev/null || true
        done
        sleep 0.2
    done
}}
seed_loop &
seeder_pid=$!

set +e
/home/lws/software/env/DeepH-pack/bin/deeph train config.toml
deeph_status=$?
set -e

touch .batch1-seeder-stop
kill "$seeder_pid" 2>/dev/null || true
wait "$seeder_pid" 2>/dev/null || true

# Keep only the directory actually used by DeepH. All other directories were
# created by the moving pre-seed window and contain no DeepH log.
for output in outputs/*; do
    [ -d "$output" ] || continue
    [ -f "$output/deepx.log" ] || rm -rf -- "$output"
done
exit "$deeph_status"
"""


def write_atomic_csv(material: str, rows: list[dict[str, str]]) -> None:
    path = evaluation_root(material) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    temporary.replace(path)


def candidates(material: str) -> list[Candidate]:
    path = ROOT / material / "runs.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = []
    for row in rows:
        job_id = row.get("job_id", "").strip()
        run_id = row.get("run_id", "").strip()
        if not job_id.isdigit() or not run_id:
            continue
        result.append(Candidate(material, run_id, job_id, ROOT / material / "runs" / run_id))
    return result


def prepare(material: str) -> list[dict[str, str]]:
    results_path = evaluation_root(material) / "results.csv"
    existing_rows: dict[str, dict[str, str]] = {}
    if results_path.is_file():
        with results_path.open(newline="") as handle:
            existing_rows = {row["run_id"]: row for row in csv.DictReader(handle)}
    rows: list[dict[str, str]] = []
    for item in candidates(material):
        state = slurm_state(item.job_id)
        row = {field: "" for field in FIELDS}
        row.update(run_id=item.run_id, job_id=item.job_id)
        if state != "COMPLETED":
            row.update(status="skipped", error=f"source training state: {state or 'UNKNOWN'}")
            rows.append(row)
            continue
        source, checkpoint_id = completed_source(item.run_dir)
        if source is None or checkpoint_id is None:
            row.update(status="skipped", error="no complete matching best params/state checkpoint")
            rows.append(row)
            continue
        item.source_output = source
        item.checkpoint_steps = checkpoint_steps(source, checkpoint_id)
        existing = existing_rows.get(item.run_id)
        if (
            existing
            and existing.get("status") in {"pending", "running", "done"}
            and existing.get("source_output_dir") == str(source)
            and existing.get("checkpoint_steps") == item.checkpoint_steps
        ):
            rows.append(existing)
            continue
        current_evaluation_dir = evaluation_dir(material, item.run_id)
        try:
            current_evaluation_dir.mkdir(parents=True, exist_ok=True)
            (current_evaluation_dir / "outputs").mkdir(exist_ok=True)
            (current_evaluation_dir / "logs").mkdir(exist_ok=True)
            compatible = compatible_source(source, current_evaluation_dir)
            (current_evaluation_dir / "config.toml").write_text(evaluation_config(item.run_dir, compatible))
            script = current_evaluation_dir / "submit.sh"
            script.write_text(submit_script(item, current_evaluation_dir))
            script.chmod(0o755)
            row.update(
                source_output_dir=str(source),
                checkpoint_steps=item.checkpoint_steps,
                status="ready",
                result_dir=str(current_evaluation_dir / "outputs"),
            )
        except (OSError, ValueError, KeyError, tomllib.TOMLDecodeError) as exc:
            row.update(status="failed", error=str(exc))
        rows.append(row)
    write_atomic_csv(material, rows)
    return rows


def update_row_job(material: str, run_id: str, job_id: str) -> None:
    path = evaluation_root(material) / "results.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["run_id"] == run_id:
            row.update(status="pending", job_id=job_id, error="")
    write_atomic_csv(material, rows)


def submit(material: str, pilot_only: bool, after: str = "") -> None:
    path = evaluation_root(material) / "results.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ready = [row for row in rows if row["status"] == "ready"]
    if pilot_only:
        ready = ready[:1]
    for row in ready:
        current_evaluation_dir = evaluation_dir(material, row["run_id"])
        command_line = ["sbatch"]
        if after:
            command_line.append(f"--dependency=afterok:{after}")
        result = subprocess.run(command_line + ["submit.sh"], cwd=current_evaluation_dir, text=True, capture_output=True)
        if result.returncode:
            row.update(status="failed", error=result.stderr.strip() or result.stdout.strip())
        else:
            match = re.search(r"(\d+)$", result.stdout.strip())
            if not match:
                row.update(status="failed", error=f"unrecognized sbatch output: {result.stdout.strip()}")
            else:
                row.update(status="pending", job_id=match.group(1), error="")
    write_atomic_csv(material, rows)


def parse_test_mae(log: Path) -> str:
    if not log.is_file():
        return ""
    text = log.read_text(errors="replace")
    patterns = (
        r"(?i)\btest[-_ ]?(?:mae|loss)\b\s*[:=]?\s*([0-9.+-eE]+)",
        r"(?i)test[^\n]{0,100}?(?:mae|loss)\s*[:=]?\s*([0-9.+-eE]+)",
    )
    values = [match.group(1) for pattern in patterns for match in re.finditer(pattern, text)]
    return values[-1] if values else ""


def refresh(material: str) -> None:
    path = evaluation_root(material) / "results.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        job_id = row["job_id"]
        if not job_id.isdigit() or row["status"] in {"ready", "skipped", "failed"}:
            continue
        state = slurm_state(job_id)
        if state in {"PENDING", "RUNNING", "CONFIGURING"}:
            row["status"] = state.lower()
            continue
        logs_found = sorted(Path(row["result_dir"]).glob("*/deepx.log"), key=lambda item: item.stat().st_mtime)
        mae = parse_test_mae(logs_found[-1]) if logs_found else ""
        row["test_mae_batch1"] = mae
        if state == "COMPLETED" and mae:
            row.update(status="done", error="")
        else:
            row.update(status="failed", error=f"evaluation state: {state}; no parseable test MAE" if not mae else f"evaluation state: {state}")
    write_atomic_csv(material, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "submit-pilot", "submit-ready", "refresh"))
    parser.add_argument("--material", choices=MATERIALS)
    parser.add_argument("--after", help="Require successful completion of colon-separated Slurm job IDs.")
    args = parser.parse_args()
    materials = (args.material,) if args.material else MATERIALS
    for material in materials:
        if args.action == "prepare":
            prepare(material)
        elif args.action == "submit-pilot":
            submit(material, pilot_only=True)
        elif args.action == "submit-ready":
            submit(material, pilot_only=False, after=args.after or "")
        else:
            refresh(material)


if __name__ == "__main__":
    main()
