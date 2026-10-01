#!/usr/bin/env python3
"""Prepare and submit the isolated C32 short basis rerun experiment.

The script is intended to run on the shared server. It never modifies the
historical runs-v3 directories: complete matching runs are recorded as reused
and missing/incomplete targets are created below the experiment root.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import re
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path


SHARE = Path("/share/lws/projects/xdeeph/legacy")
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
NODE = "qdd10nb24a10g1"
EXPERIMENT = "basis-short-rerun-20260927"
GAUSSIAN_VALUES = (32, 64, 96, 192)
BESSEL_VALUES = (12, 16, 32, 64)
BACKBONES = {"CrI3": "wide-blocks-5", "NiBr2": "wide-lr-2p5e-4"}


def material_root(material: str) -> Path:
    return SHARE / material


def experiment_root(material: str) -> Path:
    return material_root(material) / "evaluations-v3" / EXPERIMENT


def legacy_root(material: str, model_id: str) -> Path:
    return material_root(material) / "runs-v3" / model_id


def target_ids() -> list[str]:
    return [*(f"basis-gaussian-n{value}" for value in GAUSSIAN_VALUES), *(f"basis-bessel-n{value}" for value in BESSEL_VALUES)]


def set_section_value(text: str, section: str, key: str, value: str) -> str:
    match = re.search(rf"(?ms)^\[{re.escape(section)}\]\n(.*?)(?=^\[|\Z)", text)
    if not match:
        raise RuntimeError(f"Missing TOML section [{section}]")
    body = match.group(1)
    assignment = f"{key} = {value}"
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if pattern.search(body):
        body = pattern.sub(assignment, body, count=1)
    else:
        body = assignment + "\n" + body
    return text[: match.start(1)] + body + text[match.end(1) :]


def config_for(material: str, model_id: str, basis_type: str, basis_num: int, run_dir: Path) -> str:
    backbone = BACKBONES[material]
    source_path = material_root(material) / "runs-v3" / backbone / "config.toml"
    text = source_path.read_text(encoding="utf-8")
    text = set_section_value(text, "data", "outputs_dir", json.dumps(str(run_dir / "outputs")))
    text = set_section_value(text, "model.advanced", "basis_type", json.dumps(basis_type))
    text = set_section_value(text, "model.advanced", "basis_num", str(basis_num))
    text = set_section_value(text, "process.train.scheduler", "wcd_warmup_steps", "1000")
    text = set_section_value(text, "process.train.scheduler", "wcd_decay_steps", "44000")
    text = re.sub(r'(?m)^note\s*=\s*".*"$', f'note = "DeepH-pack {material} {model_id} {EXPERIMENT}"', text, count=1)
    return text


def config_values(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    advanced = config["model"]["advanced"]
    scheduler = config["process"]["train"]["scheduler"]
    optimizer = config["process"]["train"]["optimizer"]
    return {
        "basis_type": advanced.get("basis_type", "gaussian"),
        "basis_num": int(advanced.get("basis_num", 0)),
        "net_irreps": advanced["net_irreps"],
        "num_blocks": int(advanced["num_blocks"]),
        "batch_size": int(config["data"]["dataloader"]["batch_size"]),
        "learning_rate": float(optimizer["init_learning_rate"]),
        "warmup_steps": int(scheduler["wcd_warmup_steps"]),
        "decay_steps": int(scheduler["wcd_decay_steps"]),
        "seed": int(config["system"]["random_seed"]),
    }


def complete_model(model_dir: Path) -> tuple[bool, Path | None]:
    model_files = sorted(model_dir.glob("outputs/*/model/variables.json"))
    logs = sorted(model_dir.glob("outputs/*/deepx.log"))
    if not model_files or not logs:
        return False, None
    latest_log = logs[-1]
    log_text = latest_log.read_text(encoding="utf-8", errors="replace")
    if "[test] Use-Best-Epoch" not in log_text:
        return False, None
    return True, model_files[-1].parent


def matching_reuse(material: str, model_id: str, basis_type: str, basis_num: int, target_config: Path) -> tuple[bool, Path | None]:
    source = legacy_root(material, model_id)
    config = source / "config.toml"
    if not config.is_file():
        return False, None
    expected = config_values(target_config)
    actual = config_values(config)
    for key in ("basis_type", "basis_num", "net_irreps", "num_blocks", "batch_size", "learning_rate", "warmup_steps", "decay_steps", "seed"):
        if actual[key] != expected[key]:
            return False, None
    complete, checkpoint = complete_model(source)
    return complete, checkpoint


def submit_script(material: str, model_id: str, run_dir: Path) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-short-{material}-{model_id}
#SBATCH --gres=gpu:1
#SBATCH -p gpu
#SBATCH --time=50:00:00
#SBATCH --nodelist={NODE}
#SBATCH --chdir={run_dir}
#SBATCH --error={run_dir}/logs/slurm-%j.err
#SBATCH --output={run_dir}/logs/slurm-%j.out
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{run_dir}/outputs" "{run_dir}/logs"
{DEEPh} train "{run_dir}/config.toml"
'''


def run_dry_run(config: Path, log: Path) -> None:
    result = subprocess.run([str(DEEPh), "train", "--dry-run", str(config)], text=True, capture_output=True)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"DeepH dry-run failed: {config}")


def prepare_material(material: str, submit: bool) -> dict[str, object]:
    root = experiment_root(material)
    runs = root / "runs"
    logs = root / "logs"
    runs.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    models: list[dict[str, object]] = []
    control = {
        "model_id": "gaussian-default-n128",
        "basis_type": "gaussian",
        "basis_num": 0,
        "effective_basis_num": 128,
        "status": "control-existing",
        "source_run": BACKBONES[material],
        "source_path": str(material_root(material) / "runs-v3" / BACKBONES[material]),
    }
    for model_id in target_ids():
        basis_type = "gaussian" if model_id.startswith("basis-gaussian-") else "bessel"
        basis_num = int(model_id.rsplit("n", 1)[1])
        run_dir = runs / model_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.toml"
        expected_text = config_for(material, model_id, basis_type, basis_num, run_dir)
        if config_path.exists() and config_path.read_text(encoding="utf-8") != expected_text:
            raise RuntimeError(f"Existing rerun config differs: {config_path}")
        if not config_path.exists():
            config_path.write_text(expected_text, encoding="utf-8")
        (run_dir / "outputs").mkdir(exist_ok=True)
        (run_dir / "logs").mkdir(exist_ok=True)
        runtime = material_root(material) / "runs-v3" / BACKBONES[material] / "runtime.json"
        if runtime.is_file() and not (run_dir / "runtime.json").exists():
            (run_dir / "runtime.json").write_bytes(runtime.read_bytes())
        reuse, checkpoint = matching_reuse(material, model_id, basis_type, basis_num, config_path)
        if reuse:
            models.append({
                "model_id": model_id, "basis_type": basis_type, "basis_num": basis_num,
                "status": "reused", "job_id": "", "config_path": str(legacy_root(material, model_id) / "config.toml"),
                "output_dir": str(legacy_root(material, model_id) / "outputs"), "checkpoint_path": str(checkpoint),
            })
            continue
        script_path = run_dir / "submit.sh"
        script_text = submit_script(material, model_id, run_dir)
        if script_path.exists() and script_path.read_text(encoding="utf-8") != script_text:
            raise RuntimeError(f"Existing rerun submit script differs: {script_path}")
        if not script_path.exists():
            script_path.write_text(script_text, encoding="utf-8")
            script_path.chmod(0o755)
        dry_run_log = run_dir / "logs" / "dry-run.log"
        run_dry_run(config_path, dry_run_log)
        job_id = ""
        status = "ready"
        if submit:
            response = subprocess.run(["sbatch", "--parsable", str(script_path)], cwd=run_dir, text=True, capture_output=True, check=True)
            job_id = response.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise RuntimeError(f"Unexpected sbatch response: {response.stdout!r}")
            status = "submitted"
        models.append({
            "model_id": model_id, "basis_type": basis_type, "basis_num": basis_num,
            "status": status, "job_id": job_id, "config_path": str(config_path),
            "output_dir": str(run_dir / "outputs"), "checkpoint_path": "",
        })
    manifest = {
        "experiment": EXPERIMENT, "material": material, "backbone_run": BACKBONES[material],
        "scheduler": {"warmup_steps": 1000, "decay_steps": 44000, "budget": 44000},
        "gaussian_targets": list(GAUSSIAN_VALUES), "bessel_targets": list(BESSEL_VALUES),
        "control": control, "models": models,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "smoothness_status": "not_started",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["model_id", "basis_type", "basis_num", "status", "job_id", "config_path", "output_dir", "checkpoint_path", "val_mae", "best_step"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in models:
            writer.writerow({field: row.get(field, "") for field in fields})
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    for material in ("CrI3", "NiBr2"):
        manifest = prepare_material(material, args.submit)
        counts = {}
        for row in manifest["models"]:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(f"{material}: {counts}")


if __name__ == "__main__":
    main()
