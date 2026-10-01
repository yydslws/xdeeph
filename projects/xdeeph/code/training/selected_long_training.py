#!/share/lws/environments/deeph/bin/python
"""Prepare and submit the four selected long-training experiments."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import re
import shutil
import subprocess
from pathlib import Path
from common.paths import run_directory


PROJECT = Path("/share/lws/projects/xdeeph")
SHORT_ROOT = PROJECT / "results"
RUN_ROOT = PROJECT / "runs"
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
TIME_LIMIT = "2-02:00:00"
MEMORY = "48G"
EXPERIMENT = "selected-long-20260928"
SPECS = (
    ("CrI3", "basis-gaussian-n32", "wide-batch-4-long"),
    ("CrI3", "basis-gaussian-n96", "wide-batch-4-long"),
    ("NiBr2", "basis-gaussian-n192", "wide-lr-2p5e-4-long"),
    ("NiBr2", "basis-gaussian-n96", "wide-lr-2p5e-4-long"),
)


def short_dir(material: str, run_id: str) -> Path:
    return SHORT_ROOT / material / "evaluations-v3" / "basis-short-rerun-20260927" / "runs" / run_id


def target_dir(material: str, run_id: str) -> Path:
    return run_directory(material, f"{run_id}-long", PROJECT)


def long_reference(material: str, run_id: str) -> Path:
    _, _, reference = next(spec for spec in SPECS if spec[:2] == (material, run_id))
    return RUN_ROOT / material / "runs-v3" / reference / "config.toml"


def section_value(text: str, section: str, key: str) -> str:
    match = re.search(rf"(?ms)^\[{re.escape(section)}\]\n(.*?)(?=^\[|\Z)", text)
    if not match:
        raise RuntimeError(f"Missing TOML section [{section}]")
    assignment = re.search(rf"(?m)^{re.escape(key)}\s*=\s*(.*?)\s*$", match.group(1))
    if not assignment:
        raise RuntimeError(f"Missing {key} in [{section}]")
    return assignment.group(1)


def set_section_value(text: str, section: str, key: str, value: str) -> str:
    match = re.search(rf"(?ms)^\[{re.escape(section)}\]\n(.*?)(?=^\[|\Z)", text)
    if not match:
        raise RuntimeError(f"Missing TOML section [{section}]")
    body = match.group(1)
    assignment = f"{key} = {value}"
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(body):
        raise RuntimeError(f"Missing {key} in [{section}]")
    body = pattern.sub(assignment, body, count=1)
    return text[: match.start(1)] + body + text[match.end(1) :]


def config_for(material: str, run_id: str, reference: Path, destination: Path) -> str:
    source = short_dir(material, run_id) / "config.toml"
    text = source.read_text(encoding="utf-8")
    reference_text = reference.read_text(encoding="utf-8")
    text = set_section_value(text, "data", "inputs_dir", f'"{PROJECT / "code" / material}"')
    text = set_section_value(text, "data", "outputs_dir", f'"{destination / "outputs"}"')
    text = set_section_value(text, "process.train", "max_epoch", section_value(reference_text, "process.train", "max_epoch"))
    text = set_section_value(text, "process.train.scheduler", "wcd_warmup_steps", section_value(reference_text, "process.train.scheduler", "wcd_warmup_steps"))
    text = set_section_value(text, "process.train.scheduler", "wcd_decay_steps", section_value(reference_text, "process.train.scheduler", "wcd_decay_steps"))
    text = re.sub(r'(?m)^note\s*=\s*".*"$', f'note = "DeepH-pack v3 {material} {run_id} {EXPERIMENT}"', text, count=1)
    return text


def submit_text(material: str, run_id: str, destination: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-long-{material}-{run_id}
#SBATCH --partition=gpu
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time={TIME_LIMIT}
#SBATCH --nodelist={NODE}
#SBATCH --cpus-per-task=1
#SBATCH --mem={MEMORY}
#SBATCH --gres=gpu:1
#SBATCH --chdir={destination}
#SBATCH --output={destination}/logs/slurm-%j.out
#SBATCH --error={destination}/logs/slurm-%j.err
#SBATCH --no-requeue
set -euo pipefail
export MPLBACKEND=Agg
export TMPDIR={PROJECT}/tmp TMP={PROJECT}/tmp TEMP={PROJECT}/tmp
export XDG_CACHE_HOME={PROJECT}/tmp/selected-long/cache
export JAX_COMPILATION_CACHE_DIR={PROJECT}/tmp/selected-long/jax
export PYTHONPYCACHEPREFIX={PROJECT}/tmp/selected-long/pycache
export MPLCONFIGDIR={PROJECT}/tmp/matplotlib
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{destination}/outputs" "{destination}/logs"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
exec {DEEPh} train "{destination}/config.toml"
'''


def prepare(material: str, run_id: str, reference_name: str) -> tuple[Path, Path]:
    destination = target_dir(material, run_id)
    source = short_dir(material, run_id)
    reference = RUN_ROOT / material / "runs-v3" / reference_name / "config.toml"
    if not (source / "config.toml").is_file():
        raise FileNotFoundError(source / "config.toml")
    if not reference.is_file():
        raise FileNotFoundError(reference)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "outputs").mkdir(exist_ok=True)
    (destination / "logs").mkdir(exist_ok=True)
    config = config_for(material, run_id, reference, destination)
    config_path = destination / "config.toml"
    script_path = destination / "submit.sh"
    for path, content in ((config_path, config), (script_path, submit_text(material, run_id, destination))):
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise RuntimeError(f"Existing file differs: {path}")
        if not path.exists():
            path.write_text(content, encoding="utf-8")
    script_path.chmod(0o755)
    runtime = source / "runtime.json"
    if runtime.is_file() and not (destination / "runtime.json").exists():
        shutil.copy2(runtime, destination / "runtime.json")
    dry_run = destination / "logs" / "dry-run.log"
    result = subprocess.run([str(DEEPh), "train", "--dry-run", str(config_path)], text=True, capture_output=True)
    dry_run.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"DeepH dry-run failed: {dry_run}")
    test = subprocess.run(["sbatch", "--test-only", str(script_path)], text=True, capture_output=True)
    (destination / "logs" / "sbatch-test-only.log").write_text(test.stdout + test.stderr, encoding="utf-8")
    if test.returncode:
        raise RuntimeError(f"sbatch --test-only failed: {destination / 'logs' / 'sbatch-test-only.log'}")
    return config_path, script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    for material, run_id, reference in SPECS:
        _, script = prepare(material, run_id, reference)
        job_id = "prepared"
        if args.submit:
            response = subprocess.run(["sbatch", "--parsable", str(script)], text=True, capture_output=True, check=True)
            job_id = response.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise RuntimeError(f"Unexpected sbatch response: {response.stdout!r}")
        print(f"{material} {run_id} {job_id}")


if __name__ == "__main__":
    main()
