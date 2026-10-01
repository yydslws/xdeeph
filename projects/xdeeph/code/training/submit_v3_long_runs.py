#!/usr/bin/env python3
"""Prepare and submit the selected v3 long-training runs in two waves."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import os

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
CODE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_ROOT / "smoothness-v3"))
from basis import DEEPh, RUNTIME_ID, read_rows, refresh as refresh_index, submit_text, values, write_rows  # noqa: E402


@dataclass(frozen=True)
class RunSpec:
    material: str
    source_run: str
    run_id: str


SPECS = (
    RunSpec("CrI3", "wide-blocks-5", "wide-blocks-5-long"),
    RunSpec("CrI3", "wide-batch-4", "wide-batch-4-long"),
    RunSpec("NiBr2", "wide-lr-2p5e-4", "wide-lr-2p5e-4-long"),
    RunSpec("NiBr2", "irreps-wide", "wide-irreps-long"),
)
WAVES = (
    (
        RunSpec("CrI3", "wide-blocks-5", "wide-blocks-5-long"),
        RunSpec("NiBr2", "wide-lr-2p5e-4", "wide-lr-2p5e-4-long"),
    ),
    (
        RunSpec("CrI3", "wide-batch-4", "wide-batch-4-long"),
        RunSpec("NiBr2", "irreps-wide", "wide-irreps-long"),
    ),
)
SCHEDULER_OVERRIDES = {"wcd_warmup_steps": "4000", "wcd_decay_steps": "202000"}


def run_dir(spec: RunSpec) -> Path:
    return ROOT / spec.material / "runs-v3" / spec.run_id


def source_dir(spec: RunSpec) -> Path:
    return ROOT / spec.material / "runs-v3" / spec.source_run


def assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(text):
        raise RuntimeError(f"Missing configuration key: {key}")
    return pattern.sub(f"{key} = {value}", text, count=1)


def config_values(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def validate_derived_config(spec: RunSpec, path: Path) -> None:
    source = config_values(source_dir(spec) / "config.toml")
    target = config_values(path)
    source_scheduler = source["process"]["train"]["scheduler"]
    target_scheduler = target["process"]["train"]["scheduler"]
    if target_scheduler["wcd_warmup_steps"] != 4000 or target_scheduler["wcd_decay_steps"] != 202000:
        raise RuntimeError(f"Wrong long scheduler in {path}")
    if target["data"]["outputs_dir"] != "./outputs":
        raise RuntimeError(f"Unexpected outputs_dir in {path}")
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
            left = left[part]
            right = right[part]
        if left[key] != right[key]:
            raise RuntimeError(f"Unexpected drift in {spec.material}/{spec.run_id}: {section}.{key}")
    for key, source_value in source_scheduler.items():
        if key not in SCHEDULER_OVERRIDES and target_scheduler[key] != source_value:
            raise RuntimeError(f"Unexpected scheduler drift in {spec.material}/{spec.run_id}: {key}")


def expected_config(spec: RunSpec) -> str:
    source = source_dir(spec)
    config = (source / "config.toml").read_text(encoding="utf-8")
    for key, value in SCHEDULER_OVERRIDES.items():
        config = assignment(config, key, value)
    return assignment(config, "note", f'"DeepH-pack v3 {spec.material} {spec.run_id}"')


def prepare(spec: RunSpec) -> dict[str, str]:
    source = source_dir(spec)
    destination = run_dir(spec)
    config = expected_config(spec)
    if destination.exists():
        config_path = destination / "config.toml"
        if not config_path.is_file() or config_path.read_text(encoding="utf-8") != config:
            raise RuntimeError(f"Existing run has unexpected configuration: {destination}")
        for required in (destination / "outputs", destination / "logs", destination / "runtime.json"):
            if not required.exists():
                raise RuntimeError(f"Existing run is incomplete: missing {required}")
    else:
        destination.mkdir(parents=True)
        (destination / "outputs").mkdir()
        (destination / "logs").mkdir()
        (destination / "config.toml").write_text(config, encoding="utf-8")
        shutil.copy2(source / "runtime.json", destination / "runtime.json")
    config_path = destination / "config.toml"
    validate_derived_config(spec, config_path)
    script = destination / "submit.sh"
    expected_script = submit_text(spec.material, spec.run_id)
    if script.exists() and script.read_text(encoding="utf-8") != expected_script:
        raise RuntimeError(f"Existing run has unexpected submit script: {script}")
    if not script.exists():
        script.write_text(expected_script, encoding="utf-8")
        script.chmod(0o755)
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(config_path)], text=True, capture_output=True)
    (destination / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed for {spec.material}/{spec.run_id}")
    subprocess.run(["sbatch", "--test-only", str(script)], check=True, text=True, capture_output=True)
    return {
        "run_id": spec.run_id,
        "material": spec.material,
        "backbone_run": spec.source_run,
        **values(config_path),
        "stage": "long",
        "status": "ready",
        "job_id": "",
        "runtime_id": RUNTIME_ID,
    }


def prepare_all() -> None:
    specs_by_material: dict[str, list[RunSpec]] = {"CrI3": [], "NiBr2": []}
    for spec in SPECS:
        specs_by_material[spec.material].append(spec)
    for material, specs in specs_by_material.items():
        rows = read_rows(material)
        indexed = {row["run_id"]: row for row in rows}
        for spec in specs:
            prepared = prepare(spec)
            existing = indexed.get(spec.run_id)
            if existing is None:
                rows.append(prepared)
                indexed[spec.run_id] = rows[-1]
                continue
            if existing.get("status") not in {"failed", "cancelled"}:
                raise RuntimeError(
                    f"{material}/{spec.run_id} is not a reusable failed run: {existing.get('status')}"
                )
            existing.update(prepared)
            existing.update({"status": "ready", "job_id": "", "val_mae": "", "best_step": ""})
        write_rows(material, rows)


def submit_one(spec: RunSpec, dependency: tuple[str, ...] = ()) -> str:
    script = run_dir(spec) / "submit.sh"
    command = ["sbatch", "--test-only"]
    if dependency:
        command.append("--dependency=afterany:" + ":".join(dependency))
    command.append(str(script))
    subprocess.run(command, cwd=run_dir(spec), text=True, capture_output=True, check=True)
    command[1] = "--parsable"
    response = subprocess.run(command, cwd=run_dir(spec), text=True, capture_output=True, check=True)
    job_id = response.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch response for {spec.run_id}: {response.stdout!r}")
    return job_id


def submit_all() -> None:
    rows_by_material = {material: read_rows(material) for material in ("CrI3", "NiBr2")}
    target_ids = {spec.run_id for spec in SPECS}
    rows = {
        row["run_id"]: row
        for material_rows in rows_by_material.values()
        for row in material_rows
        if row["run_id"] in target_ids
    }
    for spec in SPECS:
        if spec.run_id not in rows or rows[spec.run_id]["status"] != "ready":
            raise RuntimeError(f"{spec.material}/{spec.run_id} is not ready to submit")

    previous_wave_jobs: tuple[str, ...] = ()
    for wave_index, wave in enumerate(WAVES, start=1):
        wave_jobs: list[str] = []
        for spec in wave:
            job_id = submit_one(spec, previous_wave_jobs)
            rows[spec.run_id]["job_id"] = job_id
            rows[spec.run_id]["status"] = "pending"
            wave_jobs.append(job_id)
            print(f"wave-{wave_index},{spec.material},{spec.run_id},{job_id},pending")
        for material, material_rows in rows_by_material.items():
            write_rows(material, material_rows)
        previous_wave_jobs = tuple(wave_jobs)


def refresh_all() -> None:
    """Refresh both material indices from Slurm state and DeepH logs."""
    for material in ("CrI3", "NiBr2"):
        refresh_index(material)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit", "refresh"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_all()
    elif args.command == "submit":
        submit_all()
    else:
        refresh_all()


if __name__ == "__main__":
    main()
