#!/usr/bin/env python3
"""Prepare and optionally submit the two matched Bessel-c4 long runs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import json
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path


from common.paths import project_root, run_directory

SHARE_ROOT = project_root()
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
BASIS_NUM = 384


@dataclass(frozen=True)
class RunSpec:
    material: str
    source_run: str
    run_id: str = "basis-bessel-c4-long"


SPECS = (
    RunSpec("CrI3", "wide-blocks-5-long"),
    RunSpec("NiBr2", "wide-lr-2p5e-4-long"),
)


def run_dir(spec: RunSpec) -> Path:
    return run_directory(spec.material, spec.run_id, SHARE_ROOT)


def source_dir(spec: RunSpec) -> Path:
    return run_directory(spec.material, spec.source_run, SHARE_ROOT)


def set_assignment(text: str, key: str, value: str) -> str:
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
    replacement = f"{key} = {value}"
    body = pattern.sub(replacement, body, count=1) if pattern.search(body) else replacement + "\n" + body
    return text[: section.start(1)] + body + text[section.end(1) :]


def submit_text(spec: RunSpec, destination: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-v3-{spec.material}-{spec.run_id}
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=50:00:00
#SBATCH --nodelist={NODE}
#SBATCH --chdir={destination}
#SBATCH --error={destination}/logs/slurm-%j.err
#SBATCH --output={destination}/logs/slurm-%j.out
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{destination}/outputs" "{destination}/logs"
{DEEPh} train "{destination}/config.toml"
'''


def expected_config(spec: RunSpec, destination: Path) -> str:
    source = source_dir(spec)
    config = (source / "config.toml").read_text(encoding="utf-8")
    config = set_assignment(config, "note", f'"DeepH-pack v3 {spec.material} {spec.run_id}"')
    config = set_assignment(config, "outputs_dir", f'"{destination / "outputs"}"')
    config = advanced_assignment(config, "basis_type", '"bessel"')
    config = advanced_assignment(config, "basis_num", str(BASIS_NUM))
    return config


def validate_config(spec: RunSpec, path: Path, destination: Path) -> None:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    source = tomllib.loads((source_dir(spec) / "config.toml").read_text(encoding="utf-8"))
    advanced = config["model"]["advanced"]
    source_advanced = source["model"]["advanced"]
    scheduler = config["process"]["train"]["scheduler"]
    source_scheduler = source["process"]["train"]["scheduler"]
    if advanced.get("basis_type") != "bessel" or advanced.get("basis_num") != BASIS_NUM:
        raise RuntimeError(f"Wrong Bessel configuration in {path}")
    if config["data"]["outputs_dir"] != str(destination / "outputs"):
        raise RuntimeError(f"Output path is not on the canonical share root: {path}")
    if scheduler.get("wcd_warmup_steps") != 4000 or scheduler.get("wcd_decay_steps") != 202000:
        raise RuntimeError(f"Wrong long scheduler in {path}")
    for section, key in (
        ("data.dataloader", "batch_size"),
        ("model.advanced", "net_irreps"),
        ("model.advanced", "num_blocks"),
        ("process.train.optimizer", "init_learning_rate"),
        ("process.train.optimizer", "muon_beta"),
        ("system", "random_seed"),
    ):
        left, right = source, config
        for part in section.split("."):
            left, right = left[part], right[part]
        if left[key] != right[key]:
            raise RuntimeError(f"Matched-backbone drift: {spec.material}/{spec.run_id} {section}.{key}")
    for key, value in source_scheduler.items():
        if key not in {"wcd_warmup_steps", "wcd_decay_steps"} and scheduler.get(key) != value:
            raise RuntimeError(f"Scheduler drift: {spec.material}/{spec.run_id} {key}")
    if source_advanced.get("net_irreps") != advanced.get("net_irreps"):
        raise RuntimeError("Backbone irreps changed")


def active_job(spec: RunSpec) -> str | None:
    output = subprocess.run(
        ["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    expected_name = f"xDeepH-v3-{spec.material}-{spec.run_id}"
    for line in output.splitlines():
        job_id, name, state = line.split("|", 2)
        if name == expected_name and state in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}:
            return job_id
    return None


def prepare(spec: RunSpec) -> Path:
    source = source_dir(spec)
    destination = run_dir(spec)
    if not source.is_dir():
        raise FileNotFoundError(f"Missing matched long source: {source}")
    config = expected_config(spec, destination)
    script = submit_text(spec, destination)
    if destination.exists():
        config_path = destination / "config.toml"
        script_path = destination / "submit.sh"
        if not config_path.is_file() or config_path.read_text(encoding="utf-8") != config:
            raise RuntimeError(f"Refusing to overwrite existing configuration: {config_path}")
        if not script_path.is_file() or script_path.read_text(encoding="utf-8") != script:
            raise RuntimeError(f"Refusing to overwrite existing submit script: {script_path}")
    else:
        destination.mkdir(parents=True)
        (destination / "outputs").mkdir()
        (destination / "logs").mkdir()
        (destination / "config.toml").write_text(config, encoding="utf-8")
        (destination / "runtime.json").write_bytes((source / "runtime.json").read_bytes())
        script_path = destination / "submit.sh"
        script_path.write_text(script, encoding="utf-8")
        script_path.chmod(0o755)
    validate_config(spec, destination / "config.toml", destination)
    if f"--nodelist={NODE}" not in (destination / "submit.sh").read_text(encoding="utf-8"):
        raise RuntimeError("Submit script is not pinned to the required node")
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(destination / "config.toml")], text=True, capture_output=True)
    (destination / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed for {spec.material}/{spec.run_id}")
    subprocess.run(["sbatch", "--test-only", str(destination / "submit.sh")], cwd=destination, text=True, capture_output=True, check=True)
    return destination


def submit(spec: RunSpec, destination: Path) -> str:
    current = active_job(spec)
    if current:
        raise RuntimeError(f"{spec.material}/{spec.run_id} already has active job {current}")
    result = subprocess.run(["sbatch", "--parsable", str(destination / "submit.sh")], cwd=destination, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch response: {result.stdout!r}")
    manifest = {
        "material": spec.material,
        "run_id": spec.run_id,
        "source_run": spec.source_run,
        "basis_type": "bessel",
        "basis_num": BASIS_NUM,
        "node": NODE,
        "outputs_dir": str(destination / "outputs"),
        "job_id": job_id,
        "status": "pending",
    }
    (destination / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return job_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit"))
    args = parser.parse_args()
    prepared = [(spec, prepare(spec)) for spec in SPECS]
    if args.command == "submit":
        for spec, destination in prepared:
            print(f"{spec.material},{spec.run_id},{submit(spec, destination)}")
    else:
        for spec, destination in prepared:
            print(f"prepared,{spec.material},{spec.run_id},{destination}")


if __name__ == "__main__":
    main()
