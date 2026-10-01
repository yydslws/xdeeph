#!/share/lws/environments/deeph/bin/python
"""Retry failed v3 training runs with checkpoint outputs stored on /share."""

from __future__ import annotations

import os

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import basis
import basis_se


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
SHARE_ROOT = Path("/share/lws/projects/xdeeph/legacy")
TOOLS = Path(os.environ.get("XDEEPH_TOOLS_ROOT", "/share/lws/projects/xdeeph/code/smoothness-v3"))


def outputs_path(material: str, run_id: str) -> Path:
    return ROOT / material / "runs-v3" / run_id / "outputs"


def share_outputs_path(material: str, run_id: str) -> Path:
    return SHARE_ROOT / material / "runs-v3" / run_id / "outputs"


def archive_outputs(material: str, run_id: str, job_id: str) -> Path:
    source = outputs_path(material, run_id)
    target = share_outputs_path(material, run_id)
    if source.is_symlink():
        if source.resolve() != target.resolve():
            raise RuntimeError(f"Unexpected outputs link for {run_id}: {source}")
        return target
    if not source.is_dir():
        raise FileNotFoundError(f"Missing outputs directory for {run_id}: {source}")
    archive = SHARE_ROOT / material / "retries" / run_id / f"failed-{job_id}" / "outputs"
    archive.parent.mkdir(parents=True, exist_ok=False)
    shutil.move(str(source), str(archive))
    target.mkdir(parents=True, exist_ok=False)
    source.symlink_to(target)
    return target


def submitted_training_job(material: str, run_id: str) -> str | None:
    name = f"xDeepH-v3-{material}-{run_id}"
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, job_name = line.split("|", 1)
        if job_name == name:
            return job_id
    return None


def parse_job_id(output: str) -> str:
    match = re.search(r"(\d+)\s*$", output)
    if not match:
        raise RuntimeError(f"Unexpected sbatch response: {output!r}")
    return match.group(1)


def retry(material: str, run_ids: list[str]) -> tuple[dict[str, str], str]:
    basis.refresh(material)
    rows = {row["run_id"]: row for row in basis.read_rows(material)}
    submitted: dict[str, str] = {}
    for run_id in run_ids:
        if run_id not in rows:
            raise RuntimeError(f"Unknown run: {run_id}")
        row = rows[run_id]
        existing = submitted_training_job(material, run_id)
        if existing:
            row["job_id"], row["status"] = existing, "pending"
            submitted[run_id] = existing
            continue
        if row.get("status") != "failed":
            raise RuntimeError(f"{run_id} is not failed: {row.get('status')}")
        archive_outputs(material, run_id, row.get("job_id", "unknown"))
        run_dir = ROOT / material / "runs-v3" / run_id
        result = subprocess.run(["sbatch", str(run_dir / "submit.sh")], cwd=run_dir, text=True, capture_output=True, check=True)
        job_id = parse_job_id(result.stdout)
        row["job_id"], row["status"] = job_id, "pending"
        submitted[run_id] = job_id
    basis.write_rows(material, list(rows.values()))
    dependency = "afterok:" + ":".join(submitted.values())
    result = subprocess.run([
        "sbatch", "--parsable", f"--job-name=xDeepH-v3-smoothness-{material}-eligible-refresh",
        f"--dependency={dependency}", str(TOOLS / "after_eligible_refresh.sh"), material,
    ], text=True, capture_output=True, check=True)
    controller = result.stdout.strip().split(";", 1)[0]
    basis_se.atomic_json(
        ROOT / material / "evaluations-v3" / "magnetic-smoothness" / "retry-training-jobs.json",
        {"training": submitted, "after_training": controller},
    )
    return submitted, controller


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("run_id", nargs="+", help="Failed run IDs to restart")
    args = parser.parse_args()
    jobs, controller = retry(args.material, args.run_id)
    print(json.dumps({"training": jobs, "after_training": controller}, indent=2))


if __name__ == "__main__":
    main()
