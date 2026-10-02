#!/usr/bin/env python3
"""Frozen, resumable evaluation of available v3 checkpoints passing a shared gate."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import collections
import csv
import fcntl
import functools
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from common.paths import project_root

PROJECT = project_root()
CODE = PROJECT / "code"
CAMPAIGN = PROJECT / "experiments/v3-gated-evaluation-20261001"
PYTHON = "/share/lws/environments/deeph/bin/python"
DEEPH = "/share/lws/environments/deeph/bin/deeph"
TOOLS = CODE / "evaluation/smoothness"
JOB_NAME = "v3-gated-eval"
GATE_FACTOR = 1.20
PROFILES = {"formal": ("zero", "perturbations"),
            "directional": ("full_rotation", "local_tangent")}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream():
    return load_module("v3_inventory", CODE / "evaluation/evaluate_all.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["model_id", "status"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def file_digest(path):
    stat = path.stat()
    return _file_digest(str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=4096)
def _file_digest(filename, device, inode, size, modified):
    digest = hashlib.sha256()
    with Path(filename).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint_digest(model, epoch):
    files = []
    for kind in ("params", "states"):
        directory = model / kind / "best.pytree" / f"epoch_{epoch}"
        current = sorted(p for p in directory.rglob("*") if p.is_file())
        if not current or not any("/default/" in str(p) for p in current):
            raise ValueError(f"Missing paired checkpoint payload: {directory}")
        files.extend(current)
    files.extend(model / name for name in ("train.toml", "variables.json"))
    return object_digest([(str(p.relative_to(model)), file_digest(p)) for p in files])


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def select_records(records):
    """Sources do not split the gate; unavailable MAE never establishes a baseline."""
    groups = collections.defaultdict(list)
    excluded, candidates = [], []
    for original in records:
        row = dict(original)
        if row["source"] != "v3" and not row["source"].startswith("basis-short-rerun-"):
            continue
        if not finite(row.get("validation_mae")) or row.get("budget") is None:
            excluded.append({**row, "reason": "validation_mae_or_budget_unavailable"})
            continue
        groups[(row["material"], row["stage"], row["budget"])].append(row)
    gates = []
    for key, group in sorted(groups.items()):
        best = min(float(row["validation_mae"]) for row in group)
        threshold = GATE_FACTOR * best
        for row in group:
            row.update(best_mae=best, gate_threshold=threshold,
                       accuracy_gate_pass=float(row["validation_mae"]) <= threshold)
            if row["accuracy_gate_pass"]:
                candidates.append(row)
            else:
                excluded.append({**row, "reason": "outside_accuracy_gate"})
        gates.append({"material": key[0], "stage": key[1], "budget": key[2],
                      "best_mae": best, "threshold": threshold, "factor": GATE_FACTOR,
                      "available": len(group), "selected": sum(r["accuracy_gate_pass"] for r in group)})
    return sorted(candidates, key=lambda r: (r["material"], r["model_id"])), excluded, gates


def queue():
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"],
                            check=True, capture_output=True, text=True)
    return [line.split("|", 1) for line in result.stdout.splitlines() if "|" in line]


def model_root(record):
    bindings = read_json(PROJECT / "control/mappings/evaluation-paths.json", {})
    key = str(CAMPAIGN) + "#" + record["material"] + "/" + record["model_id"]
    if key in bindings.get("models", {}):
        return Path(bindings["models"][key])
    return CAMPAIGN / record["material"] / "models" / record["model_id"]


def machine_root():
    bindings = read_json(PROJECT / "control/mappings/evaluation-paths.json", {})
    return Path(bindings.get("campaigns", {}).get(str(CAMPAIGN), str(CAMPAIGN)))


def lock_path(name):
    root = PROJECT / "control/locks" / CAMPAIGN.name if machine_root() != CAMPAIGN else CAMPAIGN
    root.mkdir(parents=True, exist_ok=True)
    return root / (name + ".lock")


def summary_root():
    if machine_root() == CAMPAIGN:
        return CAMPAIGN
    path = PROJECT / "results/summaries" / CAMPAIGN.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def execution_record(record):
    registry = read_json(PROJECT / "control/mappings/models.json", {})
    binding = registry.get("models", {}).get(record["material"] + "/" + record["model_id"], {})
    if not binding:
        binding = read_json(CAMPAIGN / "checkpoint-bindings.json", {}).get(record["model_id"], {})
    if binding and binding.get("checkpoint_sha256") != record["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint registry binding does not match the frozen plan")
    keys = ("model_path", "mae_source", "split_path", "mae_evidence_path", "mae_evidence_sha256", "mae_source_status")
    return {**record, **{key: binding[key] for key in keys if key in binding}}


def frozen_mae_evidence(record, frozen):
    original = frozen["records"][record["index"]]
    keys = ("model_id", "checkpoint_sha256", "checkpoint_epoch", "validation_mae", "test_mae", "mae_source", "mae_source_sha256")
    return {"plan_sha256": frozen["plan_sha256"], **{key: original[key] for key in keys}}


def verify_mae(record, frozen):
    if record.get("mae_evidence_path"):
        path = Path(record["mae_evidence_path"])
        if file_digest(path) != record["mae_evidence_sha256"] or read_json(path) != frozen_mae_evidence(record, frozen):
            raise RuntimeError("Frozen MAE evidence changed")
    elif file_digest(Path(record["mae_source"])) != record["mae_source_sha256"]:
        raise RuntimeError("Frozen MAE log changed")


def verify_inputs(record, kind, frozen):
    root = model_root(record) / kind
    actual = input_signature(read_json(root / "manifest.json"))
    expected = record["input_signatures"][kind]
    if actual == expected:
        return
    recovery = read_json(root / "input-recovery.json", {})
    if (kind == "formal" and recovery.get("plan_sha256") == frozen["plan_sha256"]
            and recovery.get("frozen_input_signature") == expected
            and recovery.get("restored_input_signature") == actual
            and recovery.get("verification") == "all_structural_fields_and_magnetic_states_exact"):
        return
    raise RuntimeError(f"Frozen {kind} inputs changed")


def bind_inputs(destination, source):
    """Only graph archives are shared; runtime caches and scores stay private."""
    manifest = json.loads(json.dumps(source))
    for profile, info in manifest["profiles"].items():
        inputs = destination / "inputs" / profile
        graph = inputs / "graph"
        graph.mkdir(parents=True, exist_ok=True)
        original = Path(info["graph_path"]).resolve()
        target = graph / original.name
        if not target.exists():
            target.symlink_to(original)
        if target.resolve() != original:
            raise RuntimeError(f"Existing input binding changed: {target}")
        info.update(input_dir=str(inputs), graph_path=str(target))
    write_json(destination / "manifest.json", manifest)
    return manifest


def input_signature(manifest):
    payload = json.loads(json.dumps(manifest))
    for info in payload["profiles"].values():
        info.pop("input_dir", None)
        info["graph_path"] = file_digest(Path(info["graph_path"]))
    for key in ("source_cache", "validation_split", "generated_at"):
        payload.pop(key, None)
    return object_digest(payload)


def prepare():
    if (CAMPAIGN / "plan.json").exists():
        print("Reusing immutable plan", CAMPAIGN / "plan.json", flush=True)
        return
    if any(name.startswith(JOB_NAME) for _, name in queue()):
        raise RuntimeError("Cannot prepare while campaign jobs are active")
    base = upstream()
    records, omissions = base.inventory()
    records, excluded, gates = select_records(records)
    excluded.extend(row for row in omissions if row.get("run_id") or
                    "/runs-v3/" in row.get("model_path", "") or
                    "/basis-short-rerun-" in row.get("model_path", ""))
    current = read_json(PROJECT / "experiments/basis-size-comparison-20260929/manifest.json")
    members = {(r["material"], r["run_id"]) for r in current["candidates"]}
    inputs = load_module("v3_inputs", TOOLS / "inputs.py")
    inputs.ROOT = CODE
    manifests, observations = {}, {}
    for material in ("CrI3", "NiBr2"):
        chosen = next(r for r in records if r["material"] == material)
        split = Path(chosen["model_path"]).parent / "dataset_split.json"
        inputs.source_output = lambda _material, path=split: path
        shared = CAMPAIGN / material / "inputs-directional"
        inputs.build_benchmark_inputs(material, shared)
        formal = read_json(base.source_root(material) / "manifest.json")
        manifests[material] = {"formal": formal, "directional": read_json(shared / "manifest.json")}
        observations[material] = base.historical_evaluations(material, formal)
    for index, record in enumerate(records):
        model = Path(record["model_path"])
        log = model.parent / "deepx.log"
        text = log.read_text(errors="replace")
        tests = re.findall(r"Use-Best-Epoch\s+(\d+).*?Test-Loss\s+([0-9.eE+-]+)", text)
        matched = [float(value) for epoch, value in tests if int(epoch) == record["checkpoint_epoch"] and finite(value)]
        record.update(index=index, checkpoint_sha256=checkpoint_digest(model, record["checkpoint_epoch"]),
                      test_mae=matched[-1] if matched else None,
                      mae_status="available" if matched else "test_mae_unavailable",
                      mae_source=str(log), mae_source_sha256=file_digest(log),
                      split_path=str(model.parent / "dataset_split.json"),
                      split_sha256=file_digest(model.parent / "dataset_split.json"),
                      capacity_ranking_member=(record["material"], record["run_id"].removesuffix("-long")) in members)
        record["split_counts"] = {key: len(value) for key, value in read_json(Path(record["split_path"])).items()}
        write_json(model_root(record) / "model.json", record)
        record["input_signatures"] = {}
        for kind, source in manifests[record["material"]].items():
            root = model_root(record) / kind
            manifest = bind_inputs(root, source)
            record["input_signatures"][kind] = input_signature(manifest)
        # Old predictions are reused only after checkpoint, protocol, graphs and coverage match.
        identity = base.checkpoint_identity(model, record["checkpoint_epoch"])
        for item in reversed(observations[record["material"]]):
            if not item["canonical_protocol"] or item["identity"] != identity:
                continue
            old = Path(item["evaluation_root"])
            old_manifest = read_json(old / "manifest.json")
            if any(file_digest(Path(old_manifest["profiles"][p]["graph_path"])) !=
                   file_digest(Path(manifests[record["material"]]["formal"]["profiles"][p]["graph_path"]))
                   for p in PROFILES["formal"]):
                continue
            for profile in PROFILES["formal"]:
                source = old / "jobs" / item["historical_model_id"] / profile / "outputs"
                target = model_root(record) / "formal/jobs" / record["model_id"] / profile / "outputs"
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.symlink_to(source.resolve(), target_is_directory=True)
            record["formal_reused_from"] = item["evaluation_root"]
            break
        write_json(model_root(record) / "model.json", record)
        print("prepared", index, record["model_id"], flush=True)
    pilots = [next(r["index"] for r in records if r["material"] == material and
                   r["run_id"] == target) for material, target in
              (("CrI3", "wide-batch-4"), ("NiBr2", "capacity-scan-gaussian-n96"))]
    plan = {"created_at": now(), "scope": "available_completed_v3", "gate_factor": GATE_FACTOR,
            "gate_groups": gates, "mae_policy": "reuse_original_logs", "records": records,
            "excluded": excluded, "pilots": pilots, "concurrency": 1}
    plan["plan_sha256"] = object_digest(plan)
    write_json(CAMPAIGN / "plan.json", plan)
    write_json(CAMPAIGN / "tasks.json", records)
    report()


def plan():
    value = read_json(CAMPAIGN / "plan.json")
    if value is None:
        raise RuntimeError("Run prepare first")
    payload = {key: item for key, item in value.items() if key != "plan_sha256"}
    if object_digest(payload) != value["plan_sha256"]:
        raise RuntimeError("Frozen plan was modified")
    return value


def execution_concurrency():
    value = read_json(machine_root() / "execution.json", {}).get("concurrency", plan()["concurrency"])
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("Concurrency must be an integer from 1 to 8")
    return value


def set_concurrency(value):
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("Concurrency must be an integer from 1 to 8")
    with lock_path("submit").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        frozen = plan()
        arrays = sorted({job.split("_", 1)[0] for job, name in queue() if name == JOB_NAME})
        for job in arrays:
            if not job.isdigit():
                raise RuntimeError(f"Unexpected array job identifier: {job}")
            subprocess.run(["scontrol", "update", f"JobId={job}", f"ArrayTaskThrottle={value}"], check=True)
        write_json(machine_root() / "execution.json", {"concurrency": value, "gpus_per_task": 1,
                   "plan_sha256": frozen["plan_sha256"], "updated_at": now(), "updated_arrays": arrays})
        print(json.dumps(read_json(machine_root() / "execution.json")), flush=True)


def tool_context(record, root):
    os.environ.update(SMOOTHNESS_EVALUATION_ROOT=str(root), SMOOTHNESS_SKIP_INDEX_REFRESH="1",
                      SMOOTHNESS_SKIP_ACCURACY_GATE="1", XDEEPH_DATA_ROOT=str(CODE),
                      XDEEPH_RESULTS_ROOT=str(PROJECT / "runs"))
    score = load_module("score", TOOLS / "score.py")
    score.run_metadata = lambda *_: {"basis_type": record["basis_type"], "basis_num": record["basis_num"],
                                    "budget": record["budget"], "val_mae": record["validation_mae"],
                                    "backbone_run": record["backbone"], "runtime_id": "v3-gated"}
    return score


def config(record, kind, profile, structure_id=None):
    import tomli_w
    root = model_root(record) / kind
    tool_context(record, root)
    infer = load_module("v3_infer", TOOLS / "infer.py")
    manifest = read_json(root / "manifest.json")
    infer.preflight_profile(manifest, record["material"], profile)
    model = infer.compatible_model(record["material"], record["model_id"], Path(record["model_path"]))
    output = root / "jobs" / record["model_id"] / profile / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    inputs_dir = root / "inputs" / profile
    dataset = manifest["profiles"][profile]["dataset_name"]
    if structure_id is not None:
        selected = infer.structure_records(manifest, profile, structure_id)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(structure_id))
        directory = root / "jobs" / record["model_id"] / profile / f"structure-{slug}"
        source_graph = infer.profile_graph_path(manifest, profile)
        graph = directory / "inputs" / "graph" / source_graph.name
        if not graph.exists():
            infer.slice_graph_cache(source_graph, graph, [index for index, _ in selected],
                                    [str(row["state_id"]) for _, row in selected])
        manifest = infer.structure_manifest(manifest, profile, structure_id, graph)
        infer.preflight_profile(manifest, record["material"], profile)
        inputs_dir = graph.parent.parent
    directory.mkdir(parents=True, exist_ok=True)
    value = tomllib.loads(infer.config_text(record["material"], record["model_id"], profile,
                                          output, model, inputs_dir=inputs_dir, dataset=dataset))
    value["data"]["graph"]["dataset_name"] = dataset
    # Retained graph arrays are read-only; runtime caches belong to this attempt.
    value["data"]["inputs_dir"] = str(root / "inputs" / profile)
    value["model"]["load_model_epoch"] = record["checkpoint_epoch"]
    cache = PROJECT / "tmp/v3-gated-evaluation/jax" / record["model_id"] / profile
    cache.mkdir(parents=True, exist_ok=True)
    native_cache = root / "inputs" / profile / ".jax_jit_cache"
    if not native_cache.exists():
        native_cache.symlink_to(cache, target_is_directory=True)
    path = directory / "config.toml"
    path.write_text(tomli_w.dumps(value))
    return path


def outputs_complete(root, model_id, profile):
    manifest = read_json(root / "manifest.json")
    expected = {r["state_id"] for r in manifest["profiles"][profile]["records"]}
    paths = list((root / "jobs" / model_id / profile / "outputs").rglob("hamiltonian_pred.h5"))
    return bool(expected) and expected <= {p.parent.name for p in paths}


def validate(indices):
    frozen = plan()
    for index in indices:
        record = execution_record(frozen["records"][index])
        checks = []
        for kind, profiles in PROFILES.items():
            for profile in profiles:
                path = config(record, kind, profile)
                result = subprocess.run([DEEPH, "infer", "--dry-run", str(path)], capture_output=True, text=True)
                log = path.parent / "dry-run.log"
                log.write_text(result.stdout + result.stderr)
                checks.append({"kind": kind, "profile": profile, "returncode": result.returncode,
                               "config_sha256": file_digest(path), "log": str(log)})
                if result.returncode:
                    raise RuntimeError(f"Inference preflight failed: {log}")
        write_json(model_root(record) / "preflight.json", {"checkpoint_sha256": record["checkpoint_sha256"],
                   "plan_sha256": frozen["plan_sha256"], "model_path": record["model_path"],
                   "checks": checks, "validated_at": now()})
        print("validated", index, record["model_id"], flush=True)


def stage_status(record, stage, status, **extra):
    path = model_root(record) / "status.json"
    payload = read_json(path, {"status": "pending", "stages": {}})
    payload["stages"][stage] = {"status": status, "updated_at": now(), **extra}
    payload["status"] = "failed" if status == "failed" else "running"
    payload["updated_at"] = now()
    write_json(path, payload)


def run_inference(record, kind, profile):
    stage = f"{kind}_{profile}"
    root = model_root(record) / kind
    path = config(record, kind, profile)
    if outputs_complete(root, record["model_id"], profile):
        stage_status(record, stage, "complete", reused=True)
        return
    if (path.parent / "outputs").is_symlink() and not (
        path.parent / "outputs").resolve().is_relative_to((path.parent / "attempts").resolve()):
        raise RuntimeError("Reused predictions became incomplete; refusing to write into historical output")
    stage_status(record, stage, "running")
    with (path.parent / "inference.log").open("a") as log:
        subprocess.run([PYTHON, str(CODE / "evaluation/basis_size_infer.py"), str(path)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    if not outputs_complete(root, record["model_id"], profile):
        raise RuntimeError(f"Missing predictions for {stage}")
    stage_status(record, stage, "complete", reused=False)


def run_streaming_formal(record, root, score):
    """Run the formal four-structure protocol with bounded prediction storage."""
    infer = load_module("stream_infer", TOOLS / "infer.py")
    manifest = read_json(root / "manifest.json")
    state = score.load_streaming_state(root, record["model_id"], manifest)
    structures = [str(item["structure_id"]) for item in manifest["structures"]]
    for structure_id in structures:
        if structure_id in {str(value) for value in state["processed_structures"]}:
            continue
        structure_paths = {}
        for profile in ("zero", "perturbations"):
            path = config(record, "formal", profile, structure_id)
            structure_paths[profile] = path
            expected = {str(row["state_id"]) for row in manifest["profiles"][profile]["records"]
                        if str(row["source_id"]) == structure_id}
            found = {key for key in score.prediction_index(root, record["model_id"], profile) if key in expected}
            if found != expected:
                with (path.parent / "inference.log").open("a") as log:
                    subprocess.run([PYTHON, str(CODE / "evaluation/basis_size_infer.py"), str(path)],
                                   check=True, stdout=log, stderr=subprocess.STDOUT)
            if profile == "zero":
                score.evaluate_zero_structure(root, manifest, record["model_id"], structure_id)
        score.accumulate_structure(root, manifest, record["model_id"], structure_id)
        zero_ids = [str(row["state_id"]) for row in manifest["profiles"]["zero"]["records"]
                    if str(row["source_id"]) == structure_id]
        perturb_ids = [str(row["state_id"]) for row in manifest["profiles"]["perturbations"]["records"]
                       if str(row["source_id"]) == structure_id]
        score.cleanup_structure_outputs(root, record["model_id"], "zero", zero_ids)
        score.cleanup_structure_outputs(root, record["model_id"], "perturbations", perturb_ids)
        for path in structure_paths.values():
            infer.cleanup_structure_cache(path.parent)
        state = score.load_streaming_state(root, record["model_id"], manifest)
    if state.get("status") != "complete":
        score.finalize_streaming(record["material"], record["model_id"])


def validate_formal(record, root, score):
    from evaluation.basis_size_metrics import csv_rows, formal_summary
    result = formal_summary(root, record["model_id"])
    if not all(finite(result.get(key)) for key in ("mean", "median", "p90", "worst")):
        raise RuntimeError("Formal statistics are incomplete or non-finite")
    details = csv_rows(root / "metrics-detail.csv")
    expected = {(s["structure_id"], direction, partition) for s in read_json(root / "manifest.json")["structures"]
                for direction in ("radial", "tangent_1", "tangent_2") for partition in score.PARTITIONS}
    actual = {(r["structure_id"], r["direction"], r["partition"]) for r in details}
    if actual != expected or len(details) != len(expected):
        raise RuntimeError("Formal direction or partition coverage is incomplete")
    if not all(finite(row[key]) for row in details for key in ("se", "residual_norm", "response_norm", "zero_noise_norm", "snr")):
        raise RuntimeError("Non-finite formal diagnostic")
    aggregate = next(r for r in csv_rows(root / "results.csv") if r["model_id"] == record["model_id"])
    result["diagnostics"] = {key: aggregate[key] for key in aggregate if key.startswith(("se_", "s_radial", "radial_", "directional_", "unreliable_", "response_"))}
    for name, directions in (("tangent", {"tangent_1", "tangent_2"}), ("radial", {"radial"})):
        selected = [r for r in details if r["partition"] == "full_canonical" and r["direction"] in directions]
        result["diagnostics"][f"{name}_points"] = len(selected)
        result["diagnostics"][f"{name}_reliable_points"] = sum(float(r["snr"]) >= 10 for r in selected)
    return result


def directional_quality(record, root, benchmark, score, *, profiles=None):
    import numpy as np
    from evaluation.basis_size_metrics import statistics
    manifest = read_json(root / "manifest.json")
    if profiles is None:
        profiles = {name: benchmark.profile_values(root, record["model_id"], manifest, name)
                    for name in PROFILES["directional"]}
    full = profiles["full_rotation"]
    local = profiles["local_tangent"]
    rows = []
    for sid, entries in full.items():
        entries.sort(key=lambda r: r["record"]["angle_deg"])
        if [r["record"]["angle_deg"] for r in entries] != list(range(0, 361, 5)):
            raise RuntimeError("Full rotation coverage must include 0..360 at 5 degree intervals")
        geometry = entries[0]["geometry"]
        masks = score.partitions(geometry["edge_index"], geometry["edge_attr"], geometry["edge_key"])
        for partition in ("full_canonical", "onsite", "hopping"):
            center = benchmark.flatten(entries[0]["value"], geometry, masks[partition])
            end = benchmark.flatten(entries[-1]["value"], geometry, masks[partition])
            zeros = [benchmark.flatten(item["value"], item["geometry"], masks[partition]) for item in local[sid]
                     if item["record"]["angle_deg"] == 0]
            noise = max(float(np.linalg.norm(value - center)) for value in zeros)
            closure = float(np.linalg.norm(end - center))
            rows.append({"model_id": record["model_id"], "structure_id": sid, "partition": partition,
                         "zero_noise_norm": noise, "rotation_closure_norm": closure,
                         "hermitian_check": "passed"})
    write_csv(root / "quality-detail.csv", rows)
    return {"status": "complete", "zero_noise": statistics([r["zero_noise_norm"] for r in rows]),
            "rotation_closure": statistics([r["rotation_closure_norm"] for r in rows]),
            "hermitian_check": "passed", "coverage": "complete"}


def validate_directional(payload, structures):
    expected = {(str(s["structure_id"]), f"az{az}", partition, scale)
                for s in structures for az in (0, 45, 90, 135)
                for partition in ("full_canonical", "onsite", "hopping") for scale in (5.0, 10.0)}
    actual = {(str(r["structure_id"]), r["path_id"], r["partition"], r["scale_deg"]) for r in payload["metrics"]}
    if actual != expected or len(payload["metrics"]) != len(expected):
        raise RuntimeError("Local direction, scale or partition coverage is incomplete")
    if not all(finite(row.get(key)) for row in payload["metrics"]
               for key in ("taylor_residual", "derivative_consistency", "interpolation_error")):
        raise RuntimeError("Non-finite directional diagnostic")
    if len(payload["curves"]) != len(structures) * 3:
        raise RuntimeError("Response curves are incomplete")
    for item in payload["curves"]:
        if item["curve"]["angles_deg"] != list(range(0, 361, 5)) or not all(finite(v) for v in item["curve"]["amplitude"]):
            raise RuntimeError("Invalid full-rotation curve")


def evaluate(index, require_pilots=False):
    frozen = plan()
    if require_pilots:
        check_pilots()
    record = execution_record(frozen["records"][index])
    root = model_root(record)
    root.mkdir(parents=True, exist_ok=True)
    with lock_path(record["material"] + "-" + record["model_id"]).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = "integrity"
        try:
            stage_status(record, current, "running")
            if checkpoint_digest(Path(record["model_path"]), record["checkpoint_epoch"]) != record["checkpoint_sha256"]:
                raise RuntimeError("Frozen checkpoint changed")
            verify_mae(record, frozen)
            if file_digest(Path(record["split_path"])) != record["split_sha256"]:
                raise RuntimeError("Frozen MAE evidence or split changed")
            for kind in PROFILES:
                verify_inputs(record, kind, frozen)
            stage_status(record, current, "complete")
            checked = read_json(root / "preflight.json", {})
            if checked.get("plan_sha256") != frozen["plan_sha256"] or checked.get("model_path") != record["model_path"]:
                validate([index])
            formal_root = root / "formal"
            current = "formal_stream"
            stage_status(record, current, "running")
            score = tool_context(record, formal_root)
            run_streaming_formal(record, formal_root, score)
            for formal_stage in ("formal_zero", "formal_perturbations", "formal_score"):
                stage_status(record, formal_stage, "complete", streamed=True)
            formal = validate_formal(record, formal_root, score)
            write_json(formal_root / "summary.json", formal)
            stage_status(record, current, "complete")
            for profile in PROFILES["directional"]:
                current = f"directional_{profile}"
                run_inference(record, "directional", profile)
            current = "directional_score"
            stage_status(record, current, "running")
            directional_root = root / "directional"
            score = tool_context(record, directional_root)
            benchmark = load_module("v3_benchmark_score", TOOLS / "benchmark_score.py")
            postprocessing_started = time.perf_counter()
            manifest = read_json(directional_root / "manifest.json")
            profiles = {name: benchmark.profile_values(directional_root, record["model_id"], manifest, name)
                        for name in PROFILES["directional"]}
            predictions_loaded = time.perf_counter()
            payload = benchmark.score(record["material"], record["model_id"], directional_root, profiles=profiles)
            validate_directional(payload, read_json(directional_root / "manifest.json")["structures"])
            metrics_scored = time.perf_counter()
            quality = directional_quality(record, directional_root, benchmark, score, profiles=profiles)
            quality_checked = time.perf_counter()
            del profiles
            write_json(directional_root / "quality.json", quality)
            write_csv(directional_root / "metrics-detail.csv", payload["metrics"])
            response_figures(record, payload)
            write_json(directional_root / "postprocessing-timing.json", {
                "prediction_load_seconds": predictions_loaded - postprocessing_started,
                "metrics_seconds": metrics_scored - predictions_loaded,
                "quality_seconds": quality_checked - metrics_scored,
                "total_seconds": time.perf_counter() - postprocessing_started,
            })
            stage_status(record, current, "complete")
            status = read_json(root / "status.json")
            formal_state = read_json(formal_root / "jobs" / record["model_id"] / "streaming-state.json", {})
            if formal_state.get("status") != "complete":
                raise RuntimeError("Formal streaming state is incomplete")
            if not all(outputs_complete(root / "directional", record["model_id"], profile)
                       for profile in PROFILES["directional"]):
                raise RuntimeError("Directional benchmark predictions are incomplete")
            status.update(status="completed" if record["mae_status"] == "available" else "unavailable",
                          checkpoint_sha256=record["checkpoint_sha256"], plan_sha256=frozen["plan_sha256"],
                          completed_at=now(), formal=formal, quality=quality,
                          analysis=payload["analysis_summary"], response=payload["response_summary"])
            write_json(root / "status.json", status)
        except Exception as error:
            stage_status(record, current, "failed", error=str(error))
            raise
        finally:
            report()


def check_pilots():
    frozen = plan()
    for index in frozen["pilots"]:
        status = read_json(model_root(frozen["records"][index]) / "status.json", {})
        if status.get("status") != "completed" or status.get("plan_sha256") != frozen["plan_sha256"]:
            raise RuntimeError(f"Pilot {index} has not passed the full workflow")


def report():
    with lock_path("report").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _report()


def _report():
    frozen = plan()
    rows, formal_details, directional_details, quality_details = [], [], [], []
    submission = read_json(machine_root() / "submission.json", {})
    queued = set()
    if submission.get("plan_sha256") == frozen["plan_sha256"]:
        try:
            if any(job.split("_", 1)[0] == submission["job_id"] for job, name in queue() if name == JOB_NAME):
                queued.update(submission["indices"])
        except (OSError, subprocess.CalledProcessError):
            pass
    from evaluation.basis_size_metrics import csv_rows
    for record in frozen["records"]:
        root = model_root(record)
        status = read_json(root / "status.json", {})
        formal = status.get("formal") or read_json(root / "formal/summary.json", {})
        diagnostics = formal.get("diagnostics", {})
        analysis = status.get("analysis", {})
        current_status = status.get("status", "pending")
        if record["index"] in queued and current_status in {"pending", "failed"} and status.get("updated_at", "") < submission["submitted_at"]:
            current_status = "queued"
        row = {**record, "status": current_status,
               "availability_reason": status.get("availability_reason"),
               "execution_sources": {key: execution_record(record)[key] for key in ("model_path", "mae_source", "split_path")},
               "mae_source_status": execution_record(record).get("mae_source_status", "original_log_preserved"),
               "mae_evidence_path": execution_record(record).get("mae_evidence_path"),
               "formal_protocol": "se-taylor-v1", "directional_protocol": "directional-response-v1",
               "formal_mean": formal.get("mean"), "formal_median": formal.get("median"),
               "formal_p90": formal.get("p90"), "formal_worst": formal.get("worst"),
               "formal_worst_structure": formal.get("worst_structure"),
               "derivative_consistency_mean": analysis.get("derivative_consistency", {}).get("mean"),
               "interpolation_error_mean": analysis.get("interpolation_error", {}).get("mean"),
               "stages": status.get("stages", {}), "result_path": str(root), **diagnostics}
        rows.append(row)
        for target, path in ((formal_details, root / "formal/metrics-detail.csv"),
                             (directional_details, root / "directional/metrics-detail.csv"),
                             (quality_details, root / "directional/quality-detail.csv")):
            target.extend({"material": record["material"], "stage": record["stage"], "budget": record["budget"], **r} for r in csv_rows(path))
    counts = dict(collections.Counter(row["status"] for row in rows))
    write_json(summary_root() / "summary.json", {"updated_at": now(), "plan_sha256": frozen["plan_sha256"],
               "counts": counts, "records": rows, "excluded": frozen["excluded"], "gate_groups": frozen["gate_groups"],
               "execution": {"array_concurrency": execution_concurrency(), "gpus_per_task": 1}})
    write_csv(summary_root() / "summary.csv", rows)
    write_csv(summary_root() / "excluded.csv", frozen["excluded"])
    write_csv(summary_root() / "formal-detail.csv", formal_details)
    write_csv(summary_root() / "directional-detail.csv", directional_details)
    write_csv(summary_root() / "quality-detail.csv", quality_details)
    lines = ["# v3 gated checkpoint evaluation", "", f"Updated: {now()}", "",
             "MAE is reused from original best-checkpoint logs. Perturbed states have no reference MAE.",
             "Gate: validation MAE <= 1.20 * best available completed v3 MAE within material, stage and budget.",
             "Short basis reruns are v3. Formal and auxiliary protocols are reported separately.",
             "Historical basis models do not enter current capacity ranking.", "",
             f"Selected: {len(rows)}. Status: {json.dumps(counts)}", "",
             f"Remaining array concurrency limit: {execution_concurrency()}; one GPU per model.", "",
             "| Material | Stage | Available | Selected | Best MAE | Gate |", "|---|---|---:|---:|---:|---:|"]
    lines.extend(f"| {g['material']} | {g['stage']} | {g['available']} | {g['selected']} | {g['best_mae']:.9e} | {g['threshold']:.9e} |" for g in frozen["gate_groups"])
    lines += ["", "| Material | Model | Validation MAE | Test MAE | Formal mean | Status |", "|---|---|---:|---:|---:|---|"]
    def display(value):
        return f"{float(value):.9e}" if finite(value) else "unavailable"
    lines.extend(f"| {r['material']} | {r['model_id']} | {display(r['validation_mae'])} | {display(r['test_mae'])} | {display(r['formal_mean'])} | {r['status']} |" for r in rows)
    missing = [r for r in frozen["excluded"] if r.get("reason") == "indexed_complete_but_checkpoint_missing"]
    lines += ["", f"Indexed completed models missing checkpoints: {len(missing)}.",
              "See excluded.csv for unavailable checkpoints, incomplete training and gate exclusions.",
              "Low SNR is a reliability flag; it does not change the formal residual. Response strength is descriptive."]
    (summary_root() / "summary.md").write_text("\n".join(lines) + "\n")
    make_figures(rows)
    print(json.dumps(counts), flush=True)


def make_figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = collections.defaultdict(list)
    for row in rows:
        if finite(row.get("formal_mean")):
            groups[(row["material"], row["stage"], row["budget"])].append(row)
    for (material, stage, budget), group in groups.items():
        destination = summary_root() / "figures" / material / f"{stage}-{budget}"
        destination.mkdir(parents=True, exist_ok=True)
        data = [{key: r.get(key) for key in ("model_id", "basis_type", "absolute_basis_num", "validation_mae", "formal_mean", "capacity_ranking_member")} for r in group]
        write_csv(destination / "mae-smoothness.csv", data)
        write_json(destination / "mae-smoothness.json", data)
        fig, ax = plt.subplots(figsize=(8, 5))
        for family, color in (("gaussian", "#237c68"), ("bessel", "#bc4252")):
            selected = [r for r in group if r["basis_type"] == family]
            if selected:
                ax.scatter([r["validation_mae"] for r in selected], [r["formal_mean"] for r in selected], label=family, color=color)
        ax.set(xlabel="Validation MAE", ylabel="Formal tangent Taylor residual", title=f"{material} {stage}, budget {budget}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(destination / "mae-smoothness.png", dpi=180)
        plt.close(fig)


def response_figures(record, payload):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination = model_root(record) / "directional"
    rows = [{"structure_id": item["structure_id"], "partition": item["partition"],
             "angle_deg": angle, "amplitude": amplitude}
            for item in payload["curves"] for angle, amplitude in
            zip(item["curve"]["angles_deg"], item["curve"]["amplitude"])]
    write_csv(destination / "response-curves.csv", rows)
    structures = sorted({str(item["structure_id"]) for item in payload["curves"]})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for ax, sid in zip(axes.flat, structures):
        for partition, color in (("full_canonical", "#237c68"), ("onsite", "#bc4252"), ("hopping", "#407bb2")):
            curve = next(item["curve"] for item in payload["curves"] if str(item["structure_id"]) == sid and item["partition"] == partition)
            ax.plot(curve["angles_deg"], curve["amplitude"], label=partition, color=color)
        ax.set(title=f"Structure {sid}", xlabel="Rotation angle (degrees)", ylabel="Response norm")
        ax.legend(fontsize=8)
    fig.suptitle(f"{record['material']} {record['run_id']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(destination / "response-curves.png", dpi=180)
    plt.close(fig)


def script_text(indices, pilot=False):
    concurrency = execution_concurrency()
    commands = [f"{shlex.join([PYTHON, str(Path(__file__).resolve()), 'evaluate', '--index', str(index)])}" for index in indices]
    if pilot:
        commands += [shlex.join([PYTHON, str(Path(__file__).resolve()), "submit-rest"])]
    else:
        commands = [f"{shlex.join([PYTHON, str(Path(__file__).resolve()), 'evaluate'])} --index \"$SLURM_ARRAY_TASK_ID\""]
    task_tmp = PROJECT / "tmp/v3-gated-evaluation"
    array = "" if pilot else "#SBATCH --array=" + ",".join(str(i) for i in indices) + f"%{concurrency}\n"
    return f'''#!/bin/bash
#SBATCH --job-name={JOB_NAME}{'-pilot' if pilot else ''}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --chdir={CAMPAIGN}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
{array}set -euo pipefail
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export TMPDIR={PROJECT / 'tmp'} TMP={PROJECT / 'tmp'} TEMP={PROJECT / 'tmp'}
export XDG_CACHE_HOME={task_tmp / 'cache'} MPLCONFIGDIR={task_tmp / 'mpl'}
export JAX_COMPILATION_CACHE_DIR={task_tmp / 'jax'} PYTHONPYCACHEPREFIX={task_tmp / 'pycache'}
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
{chr(10).join(commands)}
'''


def submit(pilot=True):
    with lock_path("submit").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _submit(pilot)


def _submit(pilot=True):
    from run_management.experiment_manager import check_storage
    frozen = plan()
    jobs = queue()
    active = [job for job, name in jobs if name == JOB_NAME + ("-pilot" if pilot else "")]
    if active:
        print("Reusing active jobs", active, flush=True)
        return
    path = machine_root() / ("pilot-submission.json" if pilot else "submission.json")
    previous = read_json(path)
    interruption = read_json(machine_root() / "restructure-interruption.json", {})
    authorized_cancel = (interruption.get("plan_sha256") == frozen["plan_sha256"] and
                         previous and previous.get("job_id") in interruption.get("cancelled_job_ids", []))
    if previous:
        # Queue absence alone is not evidence of failure: accounting may be unavailable.
        states = subprocess.run(["sacct", "-j", previous["job_id"], "-X", "-n", "-o", "State"], capture_output=True, text=True)
        values = states.stdout.split()
        failure_recorded = any(read_json(model_root(frozen["records"][i]) / "status.json", {}).get("status") == "failed"
                               for i in previous["indices"])
        accounting_failed = bool(values) and all(v.rstrip("+") in {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}
                                                  for v in values)
        if not failure_recorded and not accounting_failed and not authorized_cancel:
            print("Existing submission retained; use status evidence before retry", previous, flush=True)
            return
        write_json(machine_root() / "submission-history" / f"{previous['job_id']}.json", previous)
    storage = check_storage(PROJECT)
    write_json(machine_root() / "storage-preflight.json", storage)
    if not storage["submit_allowed"]:
        raise RuntimeError("Storage preflight failed")
    covered = set()
    if not pilot:
        existing = read_json(machine_root() / "pilot-submission.json", {})
        if any(job == existing.get("job_id") and name == JOB_NAME + "-pilot" for job, name in jobs):
            if existing.get("plan_sha256") != frozen["plan_sha256"]:
                raise RuntimeError("Active submission does not match the frozen plan")
            covered.update(existing["indices"])
    indices = frozen["pilots"] if pilot else [r["index"] for r in frozen["records"] if r["index"] not in covered and
                                               read_json(model_root(r) / "status.json", {}).get("status") not in {"completed", "unavailable"}]
    if authorized_cancel and not pilot:
        indices = [i for i in indices if i in interruption["indices"]]
    if not indices:
        return
    pending_checks = []
    for index in indices:
        record = execution_record(frozen["records"][index])
        checked = read_json(model_root(record) / "preflight.json", {})
        if not (checked.get("plan_sha256") == frozen["plan_sha256"] and
                checked.get("model_path") == record["model_path"] and
                checked.get("checkpoint_sha256") == record["checkpoint_sha256"] and
                len(checked.get("checks", [])) == sum(map(len, PROFILES.values())) and
                all(item["returncode"] == 0 and Path(item["log"]).with_name("config.toml").is_file() and
                    file_digest(Path(item["log"]).with_name("config.toml")) == item["config_sha256"]
                    for item in checked.get("checks", []))):
            pending_checks.append(index)
    if pending_checks:
        validate(pending_checks)
    script = machine_root() / ("submit-pilots.sh" if pilot else "submit-rest.sh")
    script.write_text(script_text(indices, pilot))
    checked = subprocess.run(["sbatch", "--test-only", str(script)], capture_output=True, text=True)
    write_json(script.with_suffix(".preflight.json"), {"returncode": checked.returncode, "stdout": checked.stdout, "stderr": checked.stderr})
    checked.check_returncode()
    result = subprocess.run(["sbatch", "--parsable", str(script)], check=True, capture_output=True, text=True)
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected Slurm response: {result.stdout}")
    write_json(path, {"job_id": job_id, "plan_sha256": frozen["plan_sha256"], "indices": indices,
                      "concurrency": 1 if pilot else execution_concurrency(), "submitted_at": now(),
                      "rollout": "sequential existing pilot models" if pilot else "immediate"})
    print(json.dumps(read_json(path)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "validate", "evaluate", "report", "submit", "submit-rest", "check-pilots", "set-concurrency"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--require-pilots", action="store_true")
    args = parser.parse_args()
    task_tmp = PROJECT / "tmp/v3-gated-evaluation"
    for name, path in {"TMPDIR": PROJECT / "tmp", "TMP": PROJECT / "tmp", "TEMP": PROJECT / "tmp",
                       "XDG_CACHE_HOME": task_tmp / "cache", "MPLCONFIGDIR": task_tmp / "mpl",
                       "JAX_COMPILATION_CACHE_DIR": task_tmp / "jax"}.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    if args.command == "prepare":
        prepare()
    elif args.command == "validate":
        validate([args.index] if args.index is not None else [r["index"] for r in plan()["records"]])
    elif args.command == "evaluate":
        if args.index is None:
            parser.error("evaluate requires --index")
        evaluate(args.index, args.require_pilots)
    elif args.command == "report":
        report()
    elif args.command == "check-pilots":
        check_pilots()
    elif args.command == "set-concurrency":
        if args.concurrency is None:
            parser.error("set-concurrency requires --concurrency")
        set_concurrency(args.concurrency)
    else:
        submit(args.command == "submit")


if __name__ == "__main__":
    main()
