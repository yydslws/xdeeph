#!/usr/bin/env python3
"""Prepare and submit selected basis size models for long training."""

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

ROOT = project_root()
RUNS = ROOT / "runs"
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
BUDGET = 202000
WARMUP = 4000


@dataclass(frozen=True)
class Spec:
    material: str
    run_id: str
    basis_type: str
    basis_num: int

    @property
    def source(self) -> Path:
        return run_directory(self.material, self.run_id, ROOT)

    @property
    def target_id(self) -> str:
        return f"{self.run_id}-long"

    @property
    def target(self) -> Path:
        return run_directory(self.material, self.target_id, ROOT)

    @property
    def job_name(self) -> str:
        return f"xDeepH-long-{self.material}-{self.run_id}"


SPECS = (
    Spec("CrI3", "capacity-scan-gaussian-n96", "gaussian", 96),
    Spec("CrI3", "capacity-scan-gaussian-default128", "gaussian", 0),
    Spec("CrI3", "capacity-scan-bessel-n12", "bessel", 12),
    Spec("CrI3", "capacity-scan-bessel-n16", "bessel", 16),
    Spec("CrI3", "capacity-scan-bessel-n20", "bessel", 20),
    Spec("CrI3", "capacity-scan-gaussian-n160", "gaussian", 160),
    Spec("NiBr2", "capacity-scan-bessel-n12", "bessel", 12),
    Spec("NiBr2", "capacity-scan-bessel-n16", "bessel", 16),
    Spec("NiBr2", "capacity-scan-bessel-n20", "bessel", 20),
    Spec("NiBr2", "capacity-scan-gaussian-n96", "gaussian", 96),
    Spec("NiBr2", "capacity-scan-gaussian-n160", "gaussian", 160),
)


def replace_line(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(text):
        raise RuntimeError(f"Missing configuration key: {key}")
    return pattern.sub(f"{key} = {value}", text, count=1)


def config_text(spec: Spec) -> str:
    source_text = (spec.source / "config.toml").read_text(encoding="utf-8")
    text = replace_line(source_text, "note", f'"DeepH-pack v3 {spec.material} {spec.target_id}"')
    text = replace_line(text, "outputs_dir", f'"{spec.target / "outputs"}"')
    text = replace_line(text, "wcd_warmup_steps", str(WARMUP))
    text = replace_line(text, "wcd_decay_steps", str(BUDGET))
    return text


def submit_text(spec: Spec) -> str:
    target = spec.target
    return f'''#!/bin/bash
#SBATCH --job-name={spec.job_name}
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --chdir={target}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer=invalid --xla_gpu_autotune_level=0"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
export TMPDIR={ROOT / 'tmp'} TMP={ROOT / 'tmp'} TEMP={ROOT / 'tmp'}
export XDG_CACHE_HOME={ROOT / 'tmp/cache'} MPLCONFIGDIR={ROOT / 'tmp/matplotlib'}
export JAX_COMPILATION_CACHE_DIR={ROOT / 'tmp/jax'} PYTHONPYCACHEPREFIX={ROOT / 'tmp/pycache'}
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
mkdir -p "{target}/outputs" "{target}/logs"
exec {DEEPh} train "{target}/config.toml"
'''


def parse(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def checkpoint_dirs(spec: Spec) -> list[Path]:
    return sorted(spec.source.glob("outputs/*/model/params/best.pytree/epoch_*"))


def validate(spec: Spec, *, source_pending: bool = False) -> None:
    source = parse(spec.source / "config.toml")
    target = parse(spec.target / "config.toml")
    source_adv = source["model"]["advanced"]
    target_adv = target["model"]["advanced"]
    actual_basis = (target_adv.get("basis_type") or ("gaussian" if "basis_num" not in target_adv else None), target_adv.get("basis_num", 0))
    if actual_basis != (spec.basis_type, spec.basis_num):
        raise RuntimeError(f"Basis mismatch in {spec.target}")
    if target["data"]["outputs_dir"] != str(spec.target / "outputs"):
        raise RuntimeError(f"Output path is not canonical: {spec.target}")
    scheduler = target["process"]["train"]["scheduler"]
    if scheduler.get("wcd_warmup_steps") != WARMUP or scheduler.get("wcd_decay_steps") != BUDGET:
        raise RuntimeError(f"Long scheduler mismatch in {spec.target}")
    for section, key in (
        ("data.dataloader", "batch_size"),
        ("model.advanced", "net_irreps"),
        ("model.advanced", "num_blocks"),
        ("process.train.optimizer", "init_learning_rate"),
        ("process.train.optimizer", "muon_beta"),
        ("system", "random_seed"),
    ):
        left = source
        right = target
        for part in section.split("."):
            left, right = left[part], right[part]
        if left[key] != right[key]:
            raise RuntimeError(f"Unexpected config drift: {spec.target_id} {section}.{key}")
    source_scheduler = source["process"]["train"]["scheduler"]
    for key, value in source_scheduler.items():
        if key not in {"wcd_warmup_steps", "wcd_decay_steps"} and scheduler.get(key) != value:
            raise RuntimeError(f"Unexpected scheduler drift: {spec.target_id} {key}")
    if not source_pending and not checkpoint_dirs(spec):
        raise RuntimeError(f"No source checkpoint found: {spec.source}")
    runtime = spec.source / "runtime.json"
    if not runtime.is_file():
        raise RuntimeError(f"Missing source runtime: {runtime}")
    script = (spec.target / "submit.sh").read_text(encoding="utf-8")
    for required in ("--partition=gpu", f"--nodelist={NODE}", "--gres=gpu:1", "/share/lws/slurm", "/share/lws/projects/xdeeph"):
        if required not in script:
            raise RuntimeError(f"Missing submit requirement {required}: {spec.target}")


def prepare(spec: Spec, dependency: str | None = None) -> None:
    if dependency:
        if not re.fullmatch(r"afterok:\d+", dependency):
            raise ValueError(f"Expected one afterok training dependency: {dependency}")
        parent = subprocess.run(
            ["scontrol", "show", "job", "-o", dependency.split(":")[1]],
            check=True, text=True, capture_output=True,
        ).stdout
        if not re.search(r"JobState=(PENDING|RUNNING|CONFIGURING|COMPLETING|COMPLETED)\b", parent):
            raise RuntimeError(f"Training dependency is not usable: {parent}")
    if not spec.source.is_dir():
        raise FileNotFoundError(spec.source)
    expected_config = config_text(spec)
    expected_script = submit_text(spec)
    if spec.target.exists():
        for name, expected in (("config.toml", expected_config), ("submit.sh", expected_script)):
            path = spec.target / name
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise RuntimeError(f"Refusing to overwrite existing {path}")
    else:
        (spec.target / "outputs").mkdir(parents=True)
        (spec.target / "logs").mkdir()
        (spec.target / "config.toml").write_text(expected_config, encoding="utf-8")
        (spec.target / "runtime.json").write_bytes((spec.source / "runtime.json").read_bytes())
        script = spec.target / "submit.sh"
        script.write_text(expected_script, encoding="utf-8")
        script.chmod(0o755)
    validate(spec, source_pending=bool(dependency))
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(spec.target / "config.toml")], text=True, capture_output=True)
    (spec.target / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed for {spec.target_id}: {dry_run.stderr}")
    command = ["sbatch", "--test-only"]
    if dependency:
        command.append(f"--dependency={dependency}")
    subprocess.run(command + [str(spec.target / "submit.sh")], cwd=spec.target, check=True, text=True)


def active_job(spec: Spec) -> str | None:
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, name, state = line.split("|", 2)
        if name == spec.job_name and state in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}:
            return job_id
    return None


def submit(spec: Spec, dependency: str | None = None) -> str:
    current = active_job(spec)
    if current:
        return f"reused-active:{current}"
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency={dependency}")
    result = subprocess.run(command + [str(spec.target / "submit.sh")], cwd=spec.target, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch response: {result.stdout!r}")
    record = {
        "material": spec.material,
        "source_run": spec.run_id,
        "run_id": spec.target_id,
        "basis_type": spec.basis_type,
        "basis_num": spec.basis_num,
        "effective_budget_steps": BUDGET,
        "runtime": json.loads((spec.target / "runtime.json").read_text(encoding="utf-8")),
        "checkpoint_source": [str(path) for path in checkpoint_dirs(spec)],
        "job_id": job_id,
        "dependency": dependency,
        "status": "pending",
    }
    (spec.target / "submission.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return job_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit"))
    args = parser.parse_args()
    for spec in SPECS:
        prepare(spec)
        if args.command == "submit":
            print(f"{spec.material},{spec.target_id},{submit(spec)}")
        else:
            print(f"prepared,{spec.material},{spec.target_id},{spec.target}")


if __name__ == "__main__":
    main()
