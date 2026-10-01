#!/usr/bin/env python3
import csv
import os
import re
import subprocess
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent
MATERIALS = ("CrI3", "NiBr2")
FIELDS = [
    "run_id", "lr", "batch_size", "num_blocks", "net_irreps",
    "muon_beta", "warmup_steps", "decay_steps", "budget", "seed",
    "val_mae", "best_epoch", "status", "job_id",
]
TRAIN_RE = re.compile(r"\[train\] Epoch (\d+) .*?Val-Loss ([0-9.eE+-]+)")

def run_text(args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, check=False)
    except OSError:
        return ""
    return result.stdout.strip()

def slurm_status(job_id):
    if not job_id:
        return ""
    state = run_text(["squeue", "-h", "-j", str(job_id), "-o", "%T"])
    if state:
        return state.splitlines()[0].strip()
    states = run_text([
        "sacct", "-X", "-j", str(job_id),
        "--format=State", "--noheader", "--parsable2",
    ])
    normalized = [line.strip().split("|")[0].split("+")[0] for line in states.splitlines() if line.strip()]
    if any(s == "RUNNING" for s in normalized):
        return "RUNNING"
    if any(s == "PENDING" for s in normalized):
        return "PENDING"
    if any(s in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"} for s in normalized):
        return "FAILED"
    if any(s == "COMPLETED" for s in normalized):
        return "COMPLETED"
    return ""

def log_metrics(run_dir):
    best = None
    completed = False
    for log in sorted((run_dir / "outputs").glob("**/deepx.log")):
        text = log.read_text(errors="replace")
        if "[test] Use-Best-Epoch" in text:
            completed = True
        for epoch, value in TRAIN_RE.findall(text):
            item = (float(value), int(epoch))
            if best is None or item < best:
                best = item
    return best, completed

def load_rows(path):
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["run_id"]: row for row in csv.DictReader(f)}

def refresh_material(material):
    csv_path = ROOT / material / "runs.csv"
    previous = load_rows(csv_path)
    rows = []
    for run_dir in sorted((ROOT / material / "runs").iterdir()):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        with (run_dir / "config.toml").open("rb") as f:
            config = tomllib.load(f)
        optimizer = config["process"]["train"]["optimizer"]
        advanced = config["model"]["advanced"]
        scheduler = config["process"]["train"]["scheduler"]
        row = dict(previous.get(run_id, {}))
        row.update({
            "run_id": run_id,
            "lr": optimizer["init_learning_rate"],
            "batch_size": config["data"]["dataloader"]["batch_size"],
            "num_blocks": advanced["num_blocks"],
            "net_irreps": advanced["net_irreps"],
            "muon_beta": optimizer["muon_beta"],
            "warmup_steps": scheduler["wcd_warmup_steps"],
            "decay_steps": scheduler["wcd_decay_steps"],
            "budget": scheduler["wcd_decay_steps"],
            "seed": config["system"]["random_seed"],
        })
        metric, log_completed = log_metrics(run_dir)
        if metric is not None:
            row["val_mae"] = f"{metric[0]:.9e}"
            row["best_epoch"] = str(metric[1])
        job_state = slurm_status(row.get("job_id", ""))
        if job_state == "RUNNING":
            row["status"] = "running"
        elif job_state == "PENDING":
            row["status"] = "pending"
        elif job_state == "COMPLETED" or log_completed:
            row["status"] = "done"
        elif job_state == "FAILED":
            row["status"] = "failed"
        elif not row.get("status"):
            row["status"] = "pending"
        for field in FIELDS:
            row.setdefault(field, "")
        rows.append({field: row.get(field, "") for field in FIELDS})
    fd, temp_name = tempfile.mkstemp(prefix=f"{material}.runs.", suffix=".csv", dir=csv_path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, csv_path)
    finally:
        temp_path.unlink(missing_ok=True)

if __name__ == "__main__":
    for material in MATERIALS:
        refresh_material(material)
