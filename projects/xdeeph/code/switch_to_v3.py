#!/usr/bin/env python3
"""Archive cancelled v2 runs and submit the same clean runs under wheel v3."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
RUNTIME_ID = "e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1"
WHEEL = "/home/lws/software/incoming/v3/deepx_pack-1.3.2-cp312-cp312-linux_x86_64.whl"
ENVIRONMENT = "/share/lws/environments/deeph"
FIELDS = [
    "run_id", "lr", "batch_size", "num_blocks", "net_irreps",
    "muon_beta", "warmup_steps", "decay_steps", "budget", "seed",
    "val_mae", "best_epoch", "status", "job_id", "runtime_id",
]
RUN_IDS = {
    "CrI3": ("baseline", "irreps-wide", "irreps-medium-wide", "blocks-5", "batch-4"),
    "NiBr2": ("baseline", "irreps-wide", "blocks-2", "irreps-add-l6", "irreps-add-l6-4", "dropout-0p05"),
}
V2_JOB_IDS = {
    "13176", "13177", "13204", "13206", "13208", "13210", "13212", "13214", "13216", "13218", "13220",
}


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    if not isinstance(value, dict):
        return {prefix: value}
    flattened: dict[str, object] = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else key
        flattened.update(flatten(child, path))
    return flattened


def value(config: dict[str, object], key: str) -> object:
    matches = [item for path, item in flatten(config).items() if path.rsplit(".", 1)[-1] == key]
    if len(matches) != 1:
        raise ValueError(f"expected one {key}, found {len(matches)}")
    return matches[0]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def archive_v2(material: str) -> None:
    path = ROOT / material / "runs-v2.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["job_id"] in V2_JOB_IDS:
            row["status"] = "cancelled"
    write_csv(path, rows)


def runtime_manifest(source: Path) -> dict[str, object]:
    manifest = json.loads(source.read_text())
    manifest.update(
        {
            "runtime_id": RUNTIME_ID,
            "wheel_path": WHEEL,
            "wheel_sha256": RUNTIME_ID,
            "environment": ENVIRONMENT,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    return manifest


def prepare_run(material: str, run_id: str) -> tuple[Path, dict[str, object]]:
    source = ROOT / material / "runs-v2" / run_id
    target = ROOT / material / "runs-v3" / run_id
    config_text = (source / "config.toml").read_text()
    if "consider_time_reversal" in config_text:
        raise ValueError(f"legacy-only field found in {source}")
    config = tomllib.loads(config_text)
    if value(config, "outputs_dir") != "./outputs":
        raise ValueError(f"unexpected outputs_dir in {source}")
    if value(config, "wcd_warmup_steps") != 1000 or value(config, "wcd_decay_steps") != 44000:
        raise ValueError(f"unexpected short-run budget in {source}")

    script = (source / "submit.sh").read_text()
    script = script.replace("xDeepH-v2-", "xDeepH-v3-")
    script = script.replace("/DeepH-pack-v2", "/DeepH-pack-v3")
    script = script.replace(str(source), str(target))
    if "DeepH-pack-v2" in script or str(source) in script:
        raise ValueError(f"v2 reference remained in submit script: {source}")

    manifest = json.dumps(runtime_manifest(source / "runtime.json"), indent=2) + "\n"
    if target.exists():
        if (target / "config.toml").read_text() != config_text:
            raise ValueError(f"existing config differs: {target}")
        if (target / "submit.sh").read_text() != script:
            raise ValueError(f"existing submit script differs: {target}")
        if json.loads((target / "runtime.json").read_text())["runtime_id"] != RUNTIME_ID:
            raise ValueError(f"existing runtime differs: {target}")
    else:
        target.mkdir(parents=True)
        (target / "outputs").mkdir()
        (target / "logs").mkdir()
        (target / "config.toml").write_text(config_text)
        (target / "submit.sh").write_text(script)
        (target / "submit.sh").chmod(0o755)
        (target / "runtime.json").write_text(manifest)
    return target, config


def existing_job(script: Path) -> tuple[str, str] | None:
    name = next(line.split("=", 1)[1].strip() for line in script.read_text().splitlines() if line.startswith("#SBATCH --job-name="))
    result = subprocess.run(["squeue", "--noheader", "--name", name, "--format", "%i|%T"], check=True, text=True, capture_output=True)
    jobs = result.stdout.strip().splitlines()
    if len(jobs) > 1:
        raise RuntimeError(f"multiple active jobs found for {name}: {jobs}")
    if not jobs:
        return None
    job_id, state = jobs[0].split("|", 1)
    return job_id, "running" if state.lower() == "running" else "pending"


def submit(script: Path) -> tuple[str, str]:
    queued = existing_job(script)
    if queued is not None:
        return queued
    subprocess.run(["sbatch", "--test-only", str(script)], check=True, text=True, capture_output=True)
    output = subprocess.run(["sbatch", str(script)], check=True, text=True, capture_output=True).stdout
    match = re.search(r"Submitted batch job (\d+)", output)
    if match is None:
        raise RuntimeError(f"could not parse sbatch output: {output}")
    job_id = match.group(1)
    state = subprocess.run(["squeue", "--noheader", "--jobs", job_id, "--format", "%T"], check=True, text=True, capture_output=True).stdout.strip().lower()
    return job_id, "running" if state == "running" else "pending"


def current_status(job_id: str, recorded: str) -> str:
    state = subprocess.run(
        ["squeue", "--noheader", "--jobs", job_id, "--format", "%T"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip().lower()
    if state == "running":
        return "running"
    if state == "pending":
        return "pending"
    return recorded


def index_row(run_id: str, config: dict[str, object], job_id: str, status: str) -> dict[str, str]:
    return {
        "run_id": run_id,
        "lr": str(value(config, "init_learning_rate")),
        "batch_size": str(value(config, "batch_size")),
        "num_blocks": str(value(config, "num_blocks")),
        "net_irreps": str(value(config, "net_irreps")),
        "muon_beta": str(value(config, "muon_beta")),
        "warmup_steps": str(value(config, "wcd_warmup_steps")),
        "decay_steps": str(value(config, "wcd_decay_steps")),
        "budget": "44000",
        "seed": str(value(config, "random_seed")),
        "val_mae": "",
        "best_epoch": "",
        "status": status,
        "job_id": job_id,
        "runtime_id": RUNTIME_ID,
    }


def main() -> None:
    for material in RUN_IDS:
        archive_v2(material)
        (ROOT / material / "runs-v3").mkdir(exist_ok=True)
        (ROOT / material / "evaluations-v3" / "batch-1").mkdir(parents=True, exist_ok=True)

    prepared = {
        material: [(run_id, *prepare_run(material, run_id)) for run_id in run_ids]
        for material, run_ids in RUN_IDS.items()
    }
    for material, runs in prepared.items():
        index = ROOT / material / "runs-v3.csv"
        if index.exists():
            with index.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        else:
            rows = []
        existing = {row["run_id"]: row for row in rows}
        for run_id, path, config in runs:
            if run_id in existing:
                job_id = existing[run_id]["job_id"]
                status = current_status(job_id, existing[run_id]["status"])
                existing[run_id]["status"] = status
                write_csv(index, rows)
            else:
                job_id, status = submit(path / "submit.sh")
                row = index_row(run_id, config, job_id, status)
                rows.append(row)
                existing[run_id] = row
                write_csv(index, rows)
            print(f"{material},{run_id},{job_id},{status}")
        results = ROOT / material / "evaluations-v3" / "batch-1" / "results.csv"
        if not results.exists():
            results.write_text("run_id,source_output_dir,checkpoint_steps,test_mae_batch1,status,job_id,result_dir,error,runtime_id\n")


if __name__ == "__main__":
    main()
