#!/usr/bin/env python3
"""Prepare and submit the two missing short Gaussian-128 basis runs.

The existing capacity-scan directories are historical evidence and are never
modified.  Each completion run gets a new identity and records its source and
the preserved incomplete candidate in provenance.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/share/lws/projects/xdeeph")
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
RUN_TAG = "retrain-20261002-basis-gaussian-default128"
SHORT_WARMUP = 1000
SHORT_DECAY = 44000

SPECS = (
    {
        "material": "CrI3",
        "backbone_run": "wide-blocks-5-long",
        "learning_rate": 5e-4,
        "num_blocks": 5,
    },
    {
        "material": "NiBr2",
        "backbone_run": "wide-lr-2p5e-4-long",
        "learning_rate": 2.5e-4,
        "num_blocks": 3,
    },
)


def run_dir(spec: dict[str, object]) -> Path:
    return ROOT / "runs" / str(spec["material"]) / "runs-v3" / RUN_TAG


def source_dir(spec: dict[str, object]) -> Path:
    return ROOT / "runs" / str(spec["material"]) / "runs-v3" / str(spec["backbone_run"])


def old_candidate_dir(spec: dict[str, object]) -> Path:
    return ROOT / "runs" / str(spec["material"]) / "runs-v3" / "capacity-scan-gaussian-default128"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_line(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(text):
        raise RuntimeError(f"Missing configuration key: {key}")
    return pattern.sub(f"{key} = {value}", text, count=1)


def advanced_assignment(text: str, key: str, value: str) -> str:
    section = re.search(r"(?ms)^\[model\.advanced\]\n(.*?)(?=^\[|\Z)", text)
    if not section:
        raise RuntimeError("Missing [model.advanced] section")
    body = section.group(1)
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    assignment = f"{key} = {value}"
    body = pattern.sub(assignment, body, count=1) if pattern.search(body) else assignment + "\n" + body
    return text[: section.start(1)] + body + text[section.end(1) :]


def config_text(spec: dict[str, object], target: Path) -> str:
    source = source_dir(spec)
    text = (source / "config.toml").read_text(encoding="utf-8")
    text = replace_line(text, "note", f'"DeepH-pack v3 {spec["material"]} {RUN_TAG}"')
    text = replace_line(text, "inputs_dir", f'"{ROOT / "code" / str(spec["material"])}"')
    text = replace_line(text, "outputs_dir", f'"{target / "outputs"}"')
    text = advanced_assignment(text, "basis_type", '"gaussian"')
    text = advanced_assignment(text, "basis_num", "0")
    text = replace_line(text, "wcd_warmup_steps", str(SHORT_WARMUP))
    text = replace_line(text, "wcd_decay_steps", str(SHORT_DECAY))
    return text


def submit_text(spec: dict[str, object], target: Path) -> str:
    job_name = f"xDeepH-retrain-{spec['material']}-basis-gaussian-default128"
    tmp_root = ROOT / "tmp" / RUN_TAG / str(spec["material"])
    return f'''#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time=50:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --chdir={target}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer=invalid --xla_gpu_autotune_level=0"
export TMPDIR={tmp_root}/tmp
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME={tmp_root}/cache
export MPLCONFIGDIR={tmp_root}/matplotlib
export JAX_COMPILATION_CACHE_DIR={tmp_root}/jax
export PYTHONPYCACHEPREFIX={tmp_root}/pycache
export MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "{target}/outputs" "{target}/logs"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
exec {DEEPh} train "{target}/config.toml"
'''


def validate_config(spec: dict[str, object], target: Path) -> None:
    import tomllib

    config = tomllib.loads((target / "config.toml").read_text(encoding="utf-8"))
    source = tomllib.loads((source_dir(spec) / "config.toml").read_text(encoding="utf-8"))
    advanced = config["model"]["advanced"]
    source_advanced = source["model"]["advanced"]
    scheduler = config["process"]["train"]["scheduler"]
    optimizer = config["process"]["train"]["optimizer"]
    source_optimizer = source["process"]["train"]["optimizer"]
    if advanced.get("basis_type") != "gaussian" or advanced.get("basis_num") != 0:
        raise RuntimeError(f"Wrong Gaussian-128 identity in {target}")
    if advanced.get("net_irreps") != "96x0e+72x1e+24x2e+12x3e+12x4e+6x5e":
        raise RuntimeError(f"Wrong backbone irreps in {target}")
    if int(advanced.get("num_blocks")) != int(spec["num_blocks"]):
        raise RuntimeError(f"Wrong block count in {target}")
    if config["data"]["dataloader"]["batch_size"] != source["data"]["dataloader"]["batch_size"]:
        raise RuntimeError(f"Batch drift in {target}")
    if optimizer["init_learning_rate"] != source_optimizer["init_learning_rate"]:
        raise RuntimeError(f"Learning-rate drift in {target}")
    if int(config["system"]["random_seed"]) != 42:
        raise RuntimeError(f"Seed drift in {target}")
    if scheduler.get("wcd_warmup_steps") != SHORT_WARMUP or scheduler.get("wcd_decay_steps") != SHORT_DECAY:
        raise RuntimeError(f"Short scheduler mismatch in {target}")
    if config["data"]["outputs_dir"] != str(target / "outputs"):
        raise RuntimeError(f"Output path is not canonical in {target}")
    if source_advanced.get("net_irreps") != advanced.get("net_irreps"):
        raise RuntimeError(f"Source backbone mismatch in {target}")


def prepare(spec: dict[str, object]) -> Path:
    source = source_dir(spec)
    target = run_dir(spec)
    if not (source / "config.toml").is_file() or not (source / "runtime.json").is_file():
        raise FileNotFoundError(f"Missing source files under {source}")
    if not (old_candidate_dir(spec) / "config.toml").is_file():
        raise FileNotFoundError(f"Missing preserved candidate under {old_candidate_dir(spec)}")
    expected_config = config_text(spec, target)
    expected_submit = submit_text(spec, target)
    if target.exists():
        for name, expected in (("config.toml", expected_config), ("submit.sh", expected_submit)):
            path = target / name
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise RuntimeError(f"Refusing to overwrite existing file: {path}")
    else:
        (target / "outputs").mkdir(parents=True)
        (target / "logs").mkdir()
        (target / "config.toml").write_text(expected_config, encoding="utf-8")
        (target / "submit.sh").write_text(expected_submit, encoding="utf-8")
        (target / "submit.sh").chmod(0o755)
        shutil.copy2(source / "runtime.json", target / "runtime.json")
    validate_config(spec, target)
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(target / "config.toml")], text=True, capture_output=True)
    (target / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed for {target}: {dry_run.stderr}")
    test_only = subprocess.run(["sbatch", "--test-only", str(target / "submit.sh")], cwd=target, text=True, capture_output=True)
    (target / "logs" / "sbatch-test-only.log").write_text(test_only.stdout + test_only.stderr, encoding="utf-8")
    if test_only.returncode:
        raise RuntimeError(f"sbatch --test-only failed for {target}: {test_only.stderr}")
    provenance = {
        "status": "prepared",
        "kind": "basis_size_completion",
        "requested_by_user": True,
        "experiment_id": "capacity-scan-20260929",
        "run_id": RUN_TAG,
        "run_dir": str(target),
        "material": spec["material"],
        "basis_type": "gaussian",
        "basis_num": 0,
        "absolute_basis_num": 128,
        "stage": "short",
        "budget": SHORT_DECAY,
        "backbone_run": spec["backbone_run"],
        "source_config": str(source / "config.toml"),
        "source_config_sha256": sha256(source / "config.toml"),
        "preserved_candidate": str(old_candidate_dir(spec)),
        "preserved_candidate_config_sha256": sha256(old_candidate_dir(spec) / "config.toml"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return target


def submit(target: Path, spec: dict[str, object]) -> str:
    output = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T"], text=True, capture_output=True, check=True).stdout
    job_name = f"xDeepH-retrain-{spec['material']}-basis-gaussian-default128"
    active = [line.split("|", 2)[0] for line in output.splitlines() if line.split("|", 2)[1] == job_name and line.split("|", 2)[2] in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}]
    if active:
        return f"reused-active:{active[0]}"
    result = subprocess.run(["sbatch", "--parsable", str(target / "submit.sh")], cwd=target, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected sbatch output: {result.stdout!r}")
    record = {
        "run_id": RUN_TAG,
        "material": spec["material"],
        "basis_type": "gaussian",
        "basis_num": 0,
        "absolute_basis_num": 128,
        "job_id": job_id,
        "run_dir": str(target),
        "config_sha256": sha256(target / "config.toml"),
        "script_sha256": sha256(target / "submit.sh"),
        "status": "submitted",
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (target / "submission.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return job_id


def write_control_record(target: Path, spec: dict[str, object], job_id: str) -> None:
    """Register the pending run without claiming a checkpoint is available."""
    material = str(spec["material"])
    record = {
        "backbone": "96x0e+72x1e+24x2e+12x3e+12x4e+6x5e",
        "basis": {
            "absolute_basis_num": 128,
            "basis_num": 0,
            "basis_num_status": "resolved",
            "basis_type": "gaussian",
            "effective_basis_num": 128,
        },
        "batch_size": 1,
        "budget": float(SHORT_DECAY),
        "display_name": "gaussian-basis128",
        "experiment_id": f"{material.lower()}-capacity-scan-20260929",
        "experiment_type": "basis_size_completion",
        "learning_rate": spec["learning_rate"],
        "material": material,
        "num_blocks": spec["num_blocks"],
        "run_id": RUN_TAG,
        "run_type": "short",
        "schema_version": "xdeeph-lifecycle-v1",
        "seed": 42,
        "source": {
            "index": str(ROOT / "experiments/basis-size-comparison-20260929/manifest.json"),
            "source_run": spec["backbone_run"],
        },
        "stage": "short",
        "training": {
            "config_path": str(target / "config.toml"),
            "checkpoint_path": str(target / "outputs"),
            "indexed_status": "pending",
            "job_id": job_id.removeprefix("reused-active:"),
            "status": "pending",
        },
        "validation": {
            "accuracy_gate": None,
            "accuracy_gate_pass": None,
            "mae": None,
            "test_mae": None,
        },
    }
    control_path = ROOT / "control" / "runs" / material / f"{RUN_TAG}.json"
    if control_path.exists():
        existing = json.loads(control_path.read_text(encoding="utf-8"))
        if existing.get("training", {}).get("job_id") not in {None, record["training"]["job_id"]}:
            raise RuntimeError(f"Refusing to overwrite control record with a different job: {control_path}")
    control_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "submit"))
    args = parser.parse_args()
    for spec in SPECS:
        target = prepare(spec)
        job_id = submit(target, spec) if args.command == "submit" else "prepared"
        if args.command == "submit":
            write_control_record(target, spec, job_id)
        print(f"{spec['material']},{target},{job_id}")


if __name__ == "__main__":
    main()
