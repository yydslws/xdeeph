#!/usr/bin/env python3
"""Move the four planned v3 long runs to /share and resume their checkpoints."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


HOME_ROOT = Path("/share/lws/projects/xdeeph/code")
SHARE_ROOT = Path("/share/lws/projects/xdeeph/legacy")
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")


@dataclass(frozen=True)
class RunSpec:
    material: str
    run_id: str
    job_id: str


SPECS = (
    RunSpec("CrI3", "wide-blocks-5-long", "13628"),
    RunSpec("CrI3", "wide-batch-4-long", "13648"),
    RunSpec("NiBr2", "wide-lr-2p5e-4-long", "13630"),
    RunSpec("NiBr2", "wide-irreps-long", "13649"),
)
WAVES = ((SPECS[0], SPECS[2]), (SPECS[1], SPECS[3]))


def home_run(spec: RunSpec) -> Path:
    return HOME_ROOT / spec.material / "runs-v3" / spec.run_id


def share_run(spec: RunSpec) -> Path:
    return SHARE_ROOT / spec.material / "runs-v3" / spec.run_id


def valid_model(outputs: Path) -> Path:
    candidates = sorted(outputs.glob("*/model"), key=lambda path: path.stat().st_mtime_ns)
    for model in reversed(candidates):
        params = {path.name for path in (model / "params" / "best.pytree").glob("epoch_*") if ".tmp" not in path.name}
        states = {path.name for path in (model / "states" / "best.pytree").glob("epoch_*") if ".tmp" not in path.name}
        paired = sorted(params & states, key=lambda name: int(name.removeprefix("epoch_")))
        if paired:
            return model
    raise RuntimeError(f"No valid paired best checkpoint under {outputs}")


def shared_config(spec: RunSpec, destination: Path) -> str:
    source = (home_run(spec) / "config.toml").read_text(encoding="utf-8")
    config = re.sub(r'(?m)^outputs_dir\s*=\s*".*"$', f'outputs_dir = "{destination / "outputs"}"', source, count=1)
    if config == source:
        raise RuntimeError(f"Could not set shared outputs_dir for {spec.run_id}")
    return config


def submit_script(spec: RunSpec, destination: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-v3-{spec.material}-{spec.run_id}
#SBATCH --gres=gpu:1
#SBATCH -p gpu
#SBATCH --time=50:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir={destination}
#SBATCH --error={destination}/logs/slurm-%j.err
#SBATCH --output={destination}/logs/slurm-%j.out
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{destination / "outputs"}" "{destination / "logs"}"
{DEEPh} train "{destination / "config.toml"}"
'''


def migrate(spec: RunSpec) -> dict[str, str]:
    source = home_run(spec)
    destination = share_run(spec)
    if destination.exists():
        return json.loads((destination / "migration.json").read_text(encoding="utf-8"))
    outputs = source / "outputs"
    resume = valid_model(outputs)
    resume_relative = resume.relative_to(outputs)
    archive = destination / "failed-attempt" / "outputs"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    archive.parent.mkdir()
    shutil.move(str(outputs), str(archive))
    outputs.symlink_to(archive)
    shutil.copy2(source / "runtime.json", destination / "runtime.json")
    (destination / "logs").mkdir()
    (destination / "config.toml").write_text(shared_config(spec, destination), encoding="utf-8")
    shared_resume = archive / resume_relative
    script = destination / "submit.sh"
    script.write_text(submit_script(spec, destination), encoding="utf-8")
    script.chmod(0o755)
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(destination / "config.toml")], text=True, capture_output=True)
    (destination / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"Dry-run failed for {spec.run_id}; see {destination / 'logs' / 'dry-run.log'}")
    subprocess.run(["sbatch", "--test-only", str(script)], check=True, text=True, capture_output=True)
    manifest = {
        "material": spec.material,
        "run_id": spec.run_id,
        "previous_job_id": spec.job_id,
        "home_outputs": str(outputs),
        "archive_outputs": str(archive),
        "resume_model": str(shared_resume),
        "outputs_dir": str(destination / "outputs"),
        "status": "ready_fresh_restart",
    }
    (destination / "migration.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def submit(spec: RunSpec, dependency: tuple[str, ...]) -> str:
    destination = share_run(spec)
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append("--dependency=afterany:" + ":".join(dependency))
    command.append(str(destination / "submit.sh"))
    result = subprocess.run(command, cwd=destination, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch response: {result.stdout!r}")
    manifest_path = destination / "migration.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({"status": "submitted", "resume_job_id": job_id})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return job_id


def restart_fresh() -> None:
    """Rebuild failed resume attempts as clean shared-storage long runs."""
    for spec in SPECS:
        destination = share_run(spec)
        manifest_path = destination / "migration.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        script = destination / "submit.sh"
        script.write_text(submit_script(spec, destination), encoding="utf-8")
        script.chmod(0o755)
        dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(destination / "config.toml")], text=True, capture_output=True)
        (destination / "logs" / "fresh-restart-dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
        if dry_run.returncode:
            raise RuntimeError(f"Fresh-restart dry-run failed for {spec.run_id}")
        manifest.update({"status": "ready_fresh_restart", "resume_mode": "fresh_restart", "resume_error": "DeepH v3 --resume raises TypeError for a CLI string path"})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    previous: tuple[str, ...] = ()
    for wave in WAVES:
        jobs = tuple(submit(spec, previous) for spec in wave)
        print(f"submitted fresh restart {','.join(jobs)}")
        previous = jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("migrate", "submit", "restart-fresh"))
    args = parser.parse_args()
    if args.command == "migrate":
        for spec in SPECS:
            manifest = migrate(spec)
            print(f"migrated {spec.material}/{spec.run_id}: {manifest['resume_model']}")
        return
    if args.command == "restart-fresh":
        restart_fresh()
        return
    previous: tuple[str, ...] = ()
    for wave in WAVES:
        jobs = tuple(submit(spec, previous) for spec in wave)
        print(f"submitted {','.join(jobs)}")
        previous = jobs


if __name__ == "__main__":
    main()
