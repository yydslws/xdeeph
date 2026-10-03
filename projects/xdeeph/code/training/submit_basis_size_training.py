#!/usr/bin/env python3
"""Prepare and submit matched Gaussian/Bessel basis size training jobs."""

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

from common.basis_semantics import basis_identity, effective_basis_num
from common.paths import project_root, run_directory


ROOT = project_root()
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
SCAN_ROOT = ROOT / "experiments" / "basis-size-comparison-20260929"
SOURCE_RUNS = {"CrI3": "wide-blocks-5-long", "NiBr2": "wide-lr-2p5e-4-long"}


@dataclass(frozen=True)
class Candidate:
    material: str
    source_run: str
    family: str
    label: str
    basis_num: int

    @property
    def run_id(self) -> str:
        return f"capacity-scan-{self.family}-{self.label}"

    @property
    def job_name(self) -> str:
        return f"xDeepH-scan-{self.material}-{self.family}-{self.label}"


def candidates() -> tuple[Candidate, ...]:
    from run_management.experiment_manager import load_basis_size_candidates
    return tuple(Candidate(material, row.get("source_run", SOURCE_RUNS[material]), row["basis_type"], row["label"], row["basis_num"])
                 for material in SOURCE_RUNS for row in load_basis_size_candidates(ROOT, material))


def source_dir(candidate: Candidate) -> Path:
    return run_directory(candidate.material, candidate.source_run, ROOT)


def destination(candidate: Candidate) -> Path:
    return run_directory(candidate.material, candidate.run_id, ROOT)


def assignment(text: str, key: str, value: str) -> str:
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


def config_text(candidate: Candidate, target: Path) -> str:
    source = source_dir(candidate)
    text = (source / "config.toml").read_text(encoding="utf-8")
    text = assignment(text, "note", f'"DeepH-pack v3 {candidate.material} {candidate.run_id}"')
    text = assignment(text, "outputs_dir", f'"{target / "outputs"}"')
    text = advanced_assignment(text, "basis_type", f'"{candidate.family}"')
    text = advanced_assignment(text, "basis_num", str(candidate.basis_num))
    text = assignment(text, "wcd_warmup_steps", "1000")
    text = assignment(text, "wcd_decay_steps", "44000")
    return text


def submit_text(candidate: Candidate, target: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name={candidate.job_name}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=50:00:00
#SBATCH --nodelist={NODE}
#SBATCH --chdir={target}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer=invalid --xla_gpu_autotune_level=0"
export TMPDIR={ROOT / 'tmp'} TMP={ROOT / 'tmp'} TEMP={ROOT / 'tmp'}
export XDG_CACHE_HOME={ROOT / 'tmp/cache'} MPLCONFIGDIR={ROOT / 'tmp/matplotlib'}
export JAX_COMPILATION_CACHE_DIR={ROOT / 'tmp/jax'} PYTHONPYCACHEPREFIX={ROOT / 'tmp/pycache'}
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{target}/outputs" "{target}/logs"
{DEEPh} train "{target}/config.toml"
'''


def validate(candidate: Candidate, target: Path) -> None:
    config = tomllib.loads((target / "config.toml").read_text(encoding="utf-8"))
    source = tomllib.loads((source_dir(candidate) / "config.toml").read_text(encoding="utf-8"))
    advanced = config["model"]["advanced"]
    scheduler = config["process"]["train"]["scheduler"]
    if basis_identity(advanced) != (candidate.family, effective_basis_num(candidate.family, candidate.basis_num)):
        raise RuntimeError(f"Wrong basis configuration for {candidate.run_id}")
    if config["data"]["outputs_dir"] != str(target / "outputs"):
        raise RuntimeError("Output path is not on /share/lws/projects/xdeeph")
    if scheduler.get("wcd_warmup_steps") != 1000 or scheduler.get("wcd_decay_steps") != 44000:
        raise RuntimeError("Wrong short scheduler")
    for section, key in (("data.dataloader", "batch_size"), ("model.advanced", "net_irreps"), ("model.advanced", "num_blocks"), ("process.train.optimizer", "init_learning_rate"), ("system", "random_seed")):
        left, right = source, config
        for part in section.split("."):
            left, right = left[part], right[part]
        if left[key] != right[key]:
            raise RuntimeError(f"Matched-backbone drift: {candidate.run_id} {section}.{key}")
    script = (target / "submit.sh").read_text(encoding="utf-8")
    for required in (f"--nodelist={NODE}", "--partition=gpu", "--gres=gpu:1"):
        if required not in script:
            raise RuntimeError(f"Missing Slurm request: {required}")
    if "/home/lws" in script:
        raise RuntimeError("Historical script needs a /share runtime before submission")


def prepare(candidate: Candidate) -> Path:
    source = source_dir(candidate)
    target = destination(candidate)
    if not source.is_dir():
        raise FileNotFoundError(source)
    expected_config = config_text(candidate, target)
    expected_script = submit_text(candidate, target)
    if target.exists():
        if (target / "config.toml").read_text(encoding="utf-8") != expected_config:
            raise RuntimeError(f"Refusing to overwrite existing scan directory: {target}")
    else:
        target.mkdir(parents=True)
        (target / "outputs").mkdir()
        (target / "logs").mkdir()
        (target / "config.toml").write_text(expected_config, encoding="utf-8")
        (target / "runtime.json").write_bytes((source / "runtime.json").read_bytes())
        script = target / "submit.sh"
        script.write_text(expected_script, encoding="utf-8")
        script.chmod(0o755)
    validate(candidate, target)
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(target / "config.toml")], text=True, capture_output=True)
    (target / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed: {candidate.run_id}")
    subprocess.run(["sbatch", "--test-only", str(target / "submit.sh")], cwd=target, text=True, capture_output=True, check=True)
    return target


def active_job(candidate: Candidate) -> str | None:
    output = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T"], text=True, capture_output=True, check=True).stdout
    for line in output.splitlines():
        job_id, name, state = line.split("|", 2)
        if name == candidate.job_name and state in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}:
            return job_id
    return None


def run_state(target: Path) -> str | None:
    """Return only a completed or checkpointed state as reusable."""
    logs = sorted(
        [*target.glob("outputs/*/deepx.log"), *target.glob("logs/slurm-*.out")],
        key=lambda path: path.stat().st_mtime_ns,
    )
    for log in reversed(logs):
        text = log.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\[done\] Training completed!|Use-Best-Epoch.*Test-Loss", text):
            return "done"
    from run_management.experiment_manager import valid_checkpoint
    if valid_checkpoint(target):
        return "checkpoint"
    return None


def config_signature(path: Path) -> tuple[object, ...]:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    advanced = config["model"]["advanced"]
    optimizer = config["process"]["train"]["optimizer"]
    scheduler = config["process"]["train"]["scheduler"]
    controls = {"model": {key: value for key, value in config["model"].items() if key != "advanced"},
                "advanced": {key: value for key, value in advanced.items() if key not in {"basis_type", "basis_num"}},
                "optimizer": optimizer, "scheduler": scheduler,
                "train": {key: value for key, value in config["process"]["train"].items() if key not in {"optimizer", "scheduler"}},
                "data": {key: value for key, value in config["data"].items() if key not in {"outputs_dir", "inputs_dir"}},
                "seed": config["system"]["random_seed"]}
    return (*basis_identity(advanced), json.dumps(controls, sort_keys=True))


def equivalent_completed_run(candidate: Candidate, target: Path) -> str | None:
    target_signature = config_signature(target / "config.toml")
    root = ROOT / "runs" / candidate.material / "runs-v3"
    for config_path in sorted(root.glob("*/config.toml")):
        run_dir = config_path.parent
        if run_dir == target:
            continue
        if config_signature(config_path) != target_signature:
            continue
        state = run_state(run_dir)
        if state:
            return f"reused:{run_dir.name}:{state}"
    return None


def equivalent_active_job(target: Path) -> str | None:
    """Find an active job whose working directory has the same config identity."""
    target_signature = config_signature(target / "config.toml")
    queue = subprocess.run(
        ["squeue", "-u", "lws", "-h", "-o", "%i|%T"],
        text=True, capture_output=True, check=True,
    ).stdout
    for line in queue.splitlines():
        job_id, state = line.split("|", 1)
        if state not in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}:
            continue
        detail = subprocess.run(["scontrol", "show", "job", "-o", job_id], text=True, capture_output=True, check=True).stdout
        match = re.search(r"(?:^| )WorkDir=(\S+)", detail)
        if not match:
            continue
        run_dir = Path(match.group(1))
        config_path = run_dir / "config.toml"
        if run_dir.resolve() == target.resolve() or not config_path.is_file():
            continue
        if config_signature(config_path) == target_signature:
            return f"reused-active:{job_id}:{run_dir.name}"
    return None


def submit(candidate: Candidate, target: Path) -> str:
    current = active_job(candidate)
    if current:
        return current
    reusable = run_state(target)
    if reusable:
        return reusable
    active_equivalent = equivalent_active_job(target)
    if active_equivalent:
        return active_equivalent
    equivalent = equivalent_completed_run(candidate, target)
    if equivalent:
        return equivalent
    previous = target / "submission.json"
    if previous.is_file():
        metadata = json.loads(previous.read_text(encoding="utf-8"))
        if metadata.get("job_id") and metadata.get("status") not in {"failed", "cancelled"}:
            accounting = subprocess.run(["sacct", "-j", str(metadata["job_id"]), "-X", "--noheader", "--parsable2", "--format=State"], text=True, capture_output=True, check=False)
            states = [line.split("|", 1)[0].strip().split()[0] for line in accounting.stdout.splitlines() if line.strip()]
            if accounting.returncode or not states or not all(state in {"FAILED", "CANCELLED"} for state in states):
                raise RuntimeError(f"Cannot confirm a failed/cancelled previous job for {candidate.run_id}; refusing duplicate submission")
    from run_management.experiment_manager import check_storage, write_json
    preflight = check_storage(ROOT)
    write_json(ROOT / "experiments/basis-size-comparison-20260929/submission-preflight.json", preflight)
    if not preflight["submit_allowed"]:
        raise RuntimeError("Capacity submission paused: storage preflight failed")
    script = (target / "submit.sh").read_text(encoding="utf-8")
    for required in ("--partition=gpu", f"--nodelist={NODE}", "--gres=gpu:1"):
        if required not in script:
            raise RuntimeError(f"Missing Slurm request: {required}")
    if "/home/lws" in script:
        raise RuntimeError("Capacity script references /home/lws")
    subprocess.run(["sbatch", "--test-only", str(target / "submit.sh")], cwd=target, text=True, capture_output=True, check=True)
    result = subprocess.run(["sbatch", "--parsable", str(target / "submit.sh")], cwd=target, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch output: {result.stdout!r}")
    (target / "submission.json").write_text(json.dumps({"material": candidate.material, "family": candidate.family, "label": candidate.label, "basis_num": candidate.basis_num, "node": NODE, "job_id": job_id, "status": "pending"}, indent=2) + "\n", encoding="utf-8")
    return job_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit"))
    args = parser.parse_args()
    records = []
    for candidate in candidates():
        target = prepare(candidate)
        job_id = submit(candidate, target) if args.command == "submit" else ""
        state = "pending" if job_id.isdigit() else (job_id or "ready")
        records.append({"material": candidate.material, "family": candidate.family, "label": candidate.label, "basis_num": candidate.basis_num, "run_id": candidate.run_id, "path": str(target), "job_id": job_id if job_id.isdigit() else "", "status": state})
        print(f"{candidate.material},{candidate.family},{candidate.label},{job_id or 'ready'}")
    SCAN_ROOT.mkdir(parents=True, exist_ok=True)
    (SCAN_ROOT / "submission-results.json").write_text(json.dumps({"candidates": records}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
