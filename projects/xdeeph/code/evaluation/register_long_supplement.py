#!/usr/bin/env python3
"""Register newly completed long capacity models and start streaming scoring."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/share/lws/projects/xdeeph")
sys.path.insert(0, str(ROOT / "code"))
from evaluation.v3_gated_evaluation import checkpoint_digest
from evaluation.evaluate_all import log_metrics

PYTHON = Path("/share/lws/environments/deeph/bin/python")
REGISTRY = ROOT / "control/mappings/models.json"
CONTROL = ROOT / "control/evaluations/long-smoothness-supplement-20261002"
TARGETS = (
    ("CrI3", "capacity-scan-bessel-n12-long", "bessel", 12),
    ("CrI3", "capacity-scan-bessel-n20-long", "bessel", 20),
    ("NiBr2", "capacity-scan-bessel-n12-long", "bessel", 12),
    ("NiBr2", "capacity-scan-bessel-n16-long", "bessel", 16),
    ("NiBr2", "capacity-scan-bessel-n20-long", "bessel", 20),
)


def read(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def checkpoint_info(model: Path) -> tuple[int, str]:
    params = {p.name for p in (model / "params" / "best.pytree").glob("epoch_*")}
    states = {p.name for p in (model / "states" / "best.pytree").glob("epoch_*")}
    common = sorted(params & states, key=lambda name: int(name.removeprefix("epoch_")))
    if not common:
        raise RuntimeError(f"No paired checkpoint in {model}")
    epoch = int(common[-1].removeprefix("epoch_"))
    return epoch, checkpoint_digest(model, epoch)


def register() -> dict[str, str]:
    registry = read(REGISTRY)
    registered = {}
    for material, run_id, basis_type, basis_num in TARGETS:
        run_dir = ROOT / "runs" / material / run_id
        models = sorted(run_dir.glob("outputs/*/model"), key=lambda path: path.stat().st_mtime_ns)
        if not models:
            raise RuntimeError(f"Training output is missing: {run_dir}")
        model = models[-1]
        log = model.parent / "deepx.log"
        text = log.read_text() if log.is_file() else ""
        if not re.search(r"\[done\] Training completed!|Use-Best-Epoch.*Test-Loss", text):
            raise RuntimeError(f"Training is not complete: {model}")
        config = tomllib.loads((model / "train.toml").read_text())
        advanced = config["model"]["advanced"]
        if (advanced.get("basis_type"), advanced.get("basis_num")) != (basis_type, basis_num):
            raise RuntimeError(f"Checkpoint basis mismatch: {model}")
        if config["process"]["train"]["scheduler"].get("wcd_decay_steps") != 202000:
            raise RuntimeError(f"Checkpoint long budget mismatch: {model}")
        epoch, checkpoint_sha256 = checkpoint_info(model)
        timestamp = model.parent.name
        model_id = f"v3-{run_id}-{timestamp}"
        key = f"{material}/{model_id}"
        validation_mae, test_mae = log_metrics(text)
        binding = {
            "model_id": model_id, "material": material, "source": "v3",
            "registration_campaign": "long-smoothness-supplement-20261002",
            "run_id": run_id, "model_path": str(model), "aliases": [str(model)],
            "checkpoint_epoch": epoch, "stage": "long", "budget": 202000,
            "basis_type": basis_type, "basis_num": basis_num, "absolute_basis_num": basis_num,
            "basis_num_status": "resolved", "checkpoint_sha256": checkpoint_sha256,
            "status": "verified", "mae_status": "available" if validation_mae is not None else "unavailable",
            "validation_mae": validation_mae, "test_mae": test_mae,
            "backbone": advanced.get("net_irreps"), "num_blocks": advanced.get("num_blocks"),
            "batch_size": config["data"]["dataloader"].get("batch_size"),
            "optimizer": config["process"]["train"].get("optimizer", {}),
            "seed": config["system"].get("random_seed"),
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        existing = registry["models"].get(key)
        if existing and (existing.get("model_path") != str(model) or existing.get("checkpoint_sha256") != checkpoint_sha256):
            raise RuntimeError(f"Registry identity changed for {key}")
        registry["models"][key] = existing or binding
        alias_key = f"{material}/{run_id}"
        aliases = registry.setdefault("aliases", {}).get(alias_key, [])
        if aliases and aliases != [key]:
            raise RuntimeError(f"Ambiguous run alias {alias_key}: {aliases}")
        registry["aliases"][alias_key] = [key]
        canonical_aliases = registry["aliases"].get(key, [])
        if canonical_aliases and canonical_aliases != [key]:
            raise RuntimeError(f"Ambiguous model alias {key}: {canonical_aliases}")
        registry["aliases"][key] = [key]
        registered[alias_key] = key
    temp = REGISTRY.with_suffix(".json.tmp")
    temp.write_text(json.dumps(registry, indent=2) + "\n")
    temp.replace(REGISTRY)
    (CONTROL / "registration.json").write_text(json.dumps(registered, indent=2) + "\n")
    return registered


def prepare_roots() -> dict[str, list[str]]:
    roots: dict[str, list[str]] = {"CrI3": [], "NiBr2": []}
    for material, run_id, _basis_type, _basis_num in TARGETS:
        root = ROOT / "results" / material / "se-taylor-v1" / run_id
        source = ROOT / "results" / material / "evaluations-v3" / "capacity-scan-20260929-long" / "manifest.json"
        if not source.is_file():
            raise RuntimeError(f"Missing long smoothness manifest: {source}")
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "manifest.json"
        if manifest.exists() and manifest.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Existing manifest differs: {manifest}")
        if not manifest.exists():
            shutil.copy2(source, manifest)
        roots[material].append(run_id)
    return roots


def submit_scoring(roots: dict[str, list[str]]) -> dict[str, dict]:
    jobs = {}
    env = os.environ.copy()
    env.update({"SMOOTHNESS_NODELIST": "qdd10nb24a10g1", "SMOOTHNESS_SKIP_INDEX_REFRESH": "1"})
    for material, run_ids in roots.items():
        for run_id in run_ids:
            root = ROOT / "results" / material / "se-taylor-v1" / run_id
            command = [str(PYTHON), str(ROOT / "code/evaluation/smoothness/share_smoothness.py"), "submit",
                       material, run_id, "--root", str(root), "--category", "long-smoothness-supplement-20261002", "--long"]
            subprocess.run(command, env=env, text=True, capture_output=True, check=True)
            jobs[f"{material}/{run_id}"] = read(root / "pipeline-jobs.json")
    (CONTROL / "scoring-submission.json").write_text(json.dumps(jobs, indent=2) + "\n")
    return jobs


if __name__ == "__main__":
    CONTROL.mkdir(parents=True, exist_ok=True)
    registered = register()
    roots = prepare_roots()
    jobs = submit_scoring(roots)
    print(json.dumps({"registered": registered, "jobs": jobs}, indent=2))
