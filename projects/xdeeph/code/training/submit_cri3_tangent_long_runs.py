#!/usr/bin/env python3
"""Submit the next CrI3 long runs selected by reliable tangent SE."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import os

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
from basis import DEEPh, RUNTIME_ID, read_rows, submit_text, values, write_rows  # noqa: E402


@dataclass(frozen=True)
class RunSpec:
    source_run: str
    run_id: str


SPECS = (
    RunSpec("basis-bessel-c2", "basis-bessel-c2-long"),
    RunSpec("basis-gaussian-c3", "basis-gaussian-c3-long"),
)
DEPENDENCIES = ("13628", "13648")
SCHEDULER_OVERRIDES = {"wcd_warmup_steps": "4000", "wcd_decay_steps": "202000"}
MATERIAL = "CrI3"


def run_dir(run_id: str) -> Path:
    return ROOT / MATERIAL / "runs-v3" / run_id


def assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(text):
        raise RuntimeError(f"Missing configuration key: {key}")
    return pattern.sub(f"{key} = {value}", text, count=1)


def expected_config(spec: RunSpec) -> str:
    text = (run_dir(spec.source_run) / "config.toml").read_text(encoding="utf-8")
    for key, value in SCHEDULER_OVERRIDES.items():
        text = assignment(text, key, value)
    return assignment(text, "note", f'"DeepH-pack v3 {MATERIAL} {spec.run_id}"')


def validate(spec: RunSpec, path: Path) -> None:
    source = tomllib.loads((run_dir(spec.source_run) / "config.toml").read_text(encoding="utf-8"))
    target = tomllib.loads(path.read_text(encoding="utf-8"))
    if target["process"]["train"]["scheduler"]["wcd_warmup_steps"] != 4000:
        raise RuntimeError(f"Wrong warmup steps: {path}")
    if target["process"]["train"]["scheduler"]["wcd_decay_steps"] != 202000:
        raise RuntimeError(f"Wrong training budget: {path}")
    if target["data"]["outputs_dir"] != "./outputs":
        raise RuntimeError(f"Unexpected output location: {path}")
    for section, key in (
        ("data.dataloader", "batch_size"),
        ("model.advanced", "net_irreps"),
        ("model.advanced", "num_blocks"),
        ("model.advanced", "basis_type"),
        ("model.advanced", "basis_num"),
        ("process.train.optimizer", "init_learning_rate"),
        ("process.train.optimizer", "muon_beta"),
        ("system", "random_seed"),
    ):
        left, right = source, target
        for part in section.split("."):
            left, right = left[part], right[part]
        if left.get(key) != right.get(key):
            raise RuntimeError(f"Unexpected configuration drift: {section}.{key}")


def prepare(spec: RunSpec) -> dict[str, str]:
    destination = run_dir(spec.run_id)
    config = expected_config(spec)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {destination}")
    destination.mkdir(parents=True)
    (destination / "outputs").mkdir()
    (destination / "logs").mkdir()
    config_path = destination / "config.toml"
    config_path.write_text(config, encoding="utf-8")
    shutil.copy2(run_dir(spec.source_run) / "runtime.json", destination / "runtime.json")
    validate(spec, config_path)
    script = destination / "submit.sh"
    script.write_text(submit_text(MATERIAL, spec.run_id), encoding="utf-8")
    script.chmod(0o755)
    dry_run = subprocess.run([str(DEEPh), "train", "--dry-run", str(config_path)], text=True, capture_output=True)
    (destination / "logs" / "dry-run.log").write_text(dry_run.stdout + dry_run.stderr, encoding="utf-8")
    if dry_run.returncode:
        raise RuntimeError(f"DeepH dry-run failed: {spec.run_id}")
    subprocess.run(["sbatch", "--test-only", str(script)], cwd=destination, text=True, capture_output=True, check=True)
    return {
        "run_id": spec.run_id,
        "material": MATERIAL,
        "backbone_run": spec.source_run,
        **values(config_path),
        "stage": "long",
        "status": "ready",
        "job_id": "",
        "runtime_id": RUNTIME_ID,
    }


def submit(spec: RunSpec) -> str:
    response = subprocess.run(
        ["sbatch", "--parsable", "--dependency=afterany:" + ":".join(DEPENDENCIES), str(run_dir(spec.run_id) / "submit.sh")],
        cwd=run_dir(spec.run_id), text=True, capture_output=True, check=True,
    )
    job_id = response.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", job_id):
        raise RuntimeError(f"Unexpected sbatch response: {response.stdout!r}")
    return job_id


def main() -> None:
    rows = read_rows(MATERIAL)
    indexed = {row["run_id"]: row for row in rows}
    for spec in SPECS:
        if spec.run_id in indexed:
            raise RuntimeError(f"Run already indexed: {spec.run_id}")
        indexed[spec.run_id] = prepare(spec)
    write_rows(MATERIAL, list(indexed.values()))
    for spec in SPECS:
        job_id = submit(spec)
        indexed[spec.run_id].update({"status": "pending", "job_id": job_id})
        write_rows(MATERIAL, list(indexed.values()))
        print(f"{spec.run_id},{job_id},pending")


if __name__ == "__main__":
    main()
