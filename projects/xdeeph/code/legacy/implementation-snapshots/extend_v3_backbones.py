#!/share/lws/environments/deeph/bin/python
"""Create the final targeted v3 backbone short runs."""

from __future__ import annotations

import os

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", "/share/lws/projects/xdeeph/legacy"))
CODE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_ROOT / "smoothness-v3"))
from basis import DEEPh, RUNTIME_ID, read_rows, submit_text, values, write_rows  # noqa: E402


WIDE = "96x0e+72x1e+24x2e+12x3e+12x4e+6x5e"


@dataclass(frozen=True)
class RunSpec:
    material: str
    run_id: str
    overrides: dict[str, str]


SPECS = (
    RunSpec("CrI3", "wide-blocks-5", {"net_irreps": f'"{WIDE}"', "num_blocks": "5"}),
    RunSpec("CrI3", "wide-batch-4", {"net_irreps": f'"{WIDE}"', "batch_size": "4"}),
    RunSpec("NiBr2", "wide-lr-2p5e-4", {"net_irreps": f'"{WIDE}"', "init_learning_rate": "2.5e-4"}),
)


def assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    if not pattern.search(text):
        raise RuntimeError(f"Missing configuration key: {key}")
    return pattern.sub(f"{key} = {value}", text, count=1)


def prepare(spec: RunSpec) -> dict[str, str]:
    directory = ROOT / spec.material / "runs-v3" / spec.run_id
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite {directory}")
    source = ROOT / spec.material / "runs-v3" / "baseline"
    config = (source / "config.toml").read_text(encoding="utf-8")
    for key, value in spec.overrides.items():
        config = assignment(config, key, value)
    config = assignment(config, "note", f'"DeepH-pack v3 {spec.material} {spec.run_id}"')
    directory.mkdir(parents=True)
    (directory / "outputs").mkdir()
    (directory / "logs").mkdir()
    (directory / "config.toml").write_text(config, encoding="utf-8")
    shutil.copy2(source / "runtime.json", directory / "runtime.json")
    script = directory / "submit.sh"
    script.write_text(submit_text(spec.material, spec.run_id), encoding="utf-8")
    script.chmod(0o755)
    check = subprocess.run([str(DEEPh), "train", "--dry-run", str(directory / "config.toml")], text=True, capture_output=True)
    (directory / "logs" / "dry-run.log").write_text(check.stdout + check.stderr, encoding="utf-8")
    if check.returncode:
        raise RuntimeError(f"Training dry-run failed for {spec.material}/{spec.run_id}")
    return {
        "run_id": spec.run_id,
        "material": spec.material,
        "backbone_run": "",
        **values(directory / "config.toml"),
        "stage": "backbone",
        "status": "ready",
        "job_id": "",
        "runtime_id": RUNTIME_ID,
    }


def prepare_all() -> None:
    by_material: dict[str, list[RunSpec]] = {"CrI3": [], "NiBr2": []}
    for spec in SPECS:
        by_material[spec.material].append(spec)
    for material, specs in by_material.items():
        rows = read_rows(material)
        existing = {row["run_id"] for row in rows}
        for spec in specs:
            if spec.run_id in existing:
                raise RuntimeError(f"{material}/{spec.run_id} is already indexed")
            rows.append(prepare(spec))
        write_rows(material, rows)


def submit_all() -> None:
    for material in ("CrI3", "NiBr2"):
        rows = read_rows(material)
        changed = False
        for row in rows:
            if row["run_id"] not in {spec.run_id for spec in SPECS if spec.material == material}:
                continue
            if row["status"] != "ready":
                raise RuntimeError(f"{material}/{row['run_id']} is not ready to submit")
            directory = ROOT / material / "runs-v3" / row["run_id"]
            response = subprocess.run(["sbatch", str(directory / "submit.sh")], cwd=directory, text=True, capture_output=True, check=True)
            match = re.search(r"(\d+)$", response.stdout.strip())
            if not match:
                raise RuntimeError(f"Unexpected sbatch output: {response.stdout!r}")
            row["job_id"], row["status"] = match.group(1), "pending"
            changed = True
        if changed:
            write_rows(material, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_all()
    else:
        submit_all()


if __name__ == "__main__":
    main()
