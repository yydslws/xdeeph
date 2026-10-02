#!/usr/bin/env python3
"""Isolated, resumable evaluation of every completed checkpoint under /share."""

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import fcntl
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tomllib
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path("/share/lws/projects/xdeeph")
CAMPAIGN = PROJECT / "experiments/all-trained-evaluation-20261001"
PYTHON = "/share/lws/environments/deeph/bin/python"
TOOLS = PROJECT / "code/evaluation/smoothness"


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, data):
    if not data:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in data)


def load_tool(name):
    spec = importlib.util.spec_from_file_location("all_trained_" + name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_epoch(model):
    params = {p.name for p in model.glob("params/best.pytree/epoch_*") if p.name.removeprefix("epoch_").isdigit()}
    states = {p.name for p in model.glob("states/best.pytree/epoch_*") if p.name.removeprefix("epoch_").isdigit()}
    common = params & states
    return max(int(name.removeprefix("epoch_")) for name in common) if common else None


def checkpoint_identity(model, epoch=None):
    epoch = checkpoint_epoch(model) if epoch is None else epoch
    if epoch is None:
        return None
    directory = model / f"params/best.pytree/epoch_{epoch}"
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    return tuple((str(p.relative_to(directory)), p.stat().st_dev, p.stat().st_ino) for p in files) or None


def canonical_path(text):
    # Translate known historical provenance paths to the canonical /share tree.
    for prefix in ("/home/lws/workdir/xDeepH", "/share/lws/xDeepH"):
        if text.startswith(prefix + "/"):
            tail = text[len(prefix) + 1:]
            material, _, remainder = tail.partition("/")
            if remainder.startswith(("runs/", "runs-v3/")):
                return PROJECT / "runs" / material / remainder
            if remainder.startswith("evaluations-v3/"):
                return PROJECT / "results" / material / remainder
    return Path(text)


def protocol_signature(manifest):
    keys = ("metric_version", "graph_type", "sigma_m", "step_multipliers", "absolute_steps",
            "radial_step_multipliers", "tangent_angles_deg", "zero_replicates", "structures")
    value = {key: manifest.get(key) for key in keys}
    value["profiles"] = {profile: {key: manifest["profiles"][profile].get(key)
                                  for key in ("dataset_name", "state_count", "records")}
                         for profile in ("zero", "perturbations")}
    return value


def log_metrics(text):
    from evaluation.basis_size_metrics import finite
    validation = [finite(x) for x in re.findall(r"Val-Loss\s+([0-9.eE+-]+)", text)]
    tests = [finite(x) for x in re.findall(r"Test-Loss\s+([0-9.eE+-]+)", text)]
    return min((x for x in validation if x is not None), default=None), next((x for x in reversed(tests) if x is not None), None)


def inventory():
    result, excluded, identities = [], [], {}
    indexed = rows(PROJECT / "results/summaries/runs.csv")
    for material in ("CrI3", "NiBr2"):
        bases = [("historical", PROJECT / "runs" / material / "runs"),
                 ("v3", PROJECT / "runs" / material / "runs-v3")]
        bases.extend((p.name, p / "runs") for p in sorted((PROJECT / "results" / material / "evaluations-v3").glob("basis-short-rerun-*")))
        for source, base in bases:
            for model in sorted(base.glob("*/outputs/*/model")):
                epoch = checkpoint_epoch(model)
                log = model.parent / "deepx.log"
                text = log.read_text(errors="replace") if log.is_file() else ""
                completed = bool(re.search(r"\[done\] Training completed!|Use-Best-Epoch.*Test-Loss", text))
                if epoch is None or not completed:
                    excluded.append({"material": material, "model_path": str(model), "reason": "checkpoint_missing" if epoch is None else "training_incomplete"})
                    continue
                identity = (material, checkpoint_identity(model, epoch))
                if identity[1] is None:
                    excluded.append({"material": material, "model_path": str(model), "reason": "empty_checkpoint"})
                    continue
                if identity in identities:
                    identities[identity]["aliases"].append(str(model))
                    continue
                config = tomllib.loads((model / "train.toml").read_text())
                advanced = config.get("model", {}).get("advanced", {})
                train = config.get("process", {}).get("train", {})
                basis_type, basis_num = advanced.get("basis_type"), advanced.get("basis_num")
                resolved_run = model.resolve().parent.parent.parent.name
                model_id = f"{source}-{resolved_run}-{model.parent.name}"
                # Old alias names are retained only as provenance, never new labels.
                if re.search(r"-c(?:0p5|1|2|3|4|6)(?:-|$)", model_id):
                    family = basis_type or "unknown"
                    absolute = 128 if family == "gaussian" and basis_num == 0 else basis_num
                    model_id = f"{source}-basis-{family}-n{absolute}-{model.parent.name}"
                validation, test = log_metrics(text)
                record = {"model_id": model_id, "material": material, "source": source,
                          "run_id": resolved_run, "model_path": str(model.resolve()), "aliases": [str(model)],
                          "checkpoint_epoch": epoch, "stage": "long" if "long" in resolved_run else "short",
                          "budget": train.get("scheduler", {}).get("wcd_decay_steps"),
                          "basis_type": basis_type, "basis_num": basis_num,
                          "absolute_basis_num": 128 if basis_type == "gaussian" and basis_num == 0 else basis_num,
                          "basis_num_status": "resolved" if basis_type and basis_num is not None else "unknown",
                          "backbone": advanced.get("net_irreps"), "num_blocks": advanced.get("num_blocks"),
                          "batch_size": config.get("data", {}).get("dataloader", {}).get("batch_size"),
                          "optimizer": train.get("optimizer", {}), "seed": config.get("system", {}).get("random_seed"),
                          "validation_mae": validation, "test_mae": test}
                result.append(record)
                identities[identity] = record
        for row in indexed:
            if row["material"] == material and row.get("training_status") == "completed":
                directory = PROJECT / "runs" / material / "runs-v3" / row["run_id"]
                if not any(checkpoint_epoch(model) is not None for model in directory.glob("outputs/*/model")):
                    excluded.append({"material": material, "run_id": row["run_id"], "reason": "indexed_complete_but_checkpoint_missing"})
    return result, excluded


def source_root(material):
    suffix = "magnetic-smoothness" if material == "CrI3" else "magnetic-smoothness-20260929-tangent-5-10-20"
    return PROJECT / "results" / material / "evaluations-v3" / suffix


def historical_evaluations(material, source_manifest):
    from evaluation.basis_size_metrics import formal_summary
    observations = []
    for root in sorted((PROJECT / "results" / material / "evaluations-v3").iterdir()):
        manifest = read_json(root / "manifest.json", {})
        if manifest.get("metric_version") != "se-taylor-v1":
            continue
        for row in rows(root / "results.csv"):
            summary = formal_summary(root, row.get("model_id", ""))
            if not summary:
                continue
            identity, epoch = None, None
            profiles = []
            for profile in ("zero", "perturbations"):
                profile_root = root / "jobs" / row["model_id"] / profile
                configs = sorted(profile_root.rglob("config*.toml"))
                stream_complete = read_json(root / "jobs" / row["model_id"] / "streaming-state.json", {}).get("status") == "complete"
                matching = []
                for path in configs:
                    config = tomllib.loads(path.read_text()).get("model", {})
                    model = canonical_path(config.get("model_dir", ""))
                    candidate_epoch = config.get("load_model_epoch", -1)
                    candidate_epoch = checkpoint_epoch(model) if candidate_epoch == -1 else candidate_epoch
                    candidate = checkpoint_identity(model, candidate_epoch)
                    predictions = list(path.parent.glob("outputs/**/hamiltonian_pred.h5"))
                    params = list((model / f"params/best.pytree/epoch_{candidate_epoch}").rglob("*"))
                    newest_param = max((p.stat().st_mtime for p in params if p.is_file()), default=math.inf)
                    expected = {str(r["state_id"]) for r in manifest["profiles"][profile]["records"]}
                    complete = {p.parent.name for p in predictions} == expected
                    if candidate and ((stream_complete and row.get("status") == "done") or
                                      (predictions and complete and newest_param <= min(p.stat().st_mtime for p in predictions))):
                        matching.append((candidate, candidate_epoch))
                unique = set(matching)
                if len(unique) == 1:
                    profiles.append(next(iter(unique)))
            if len(profiles) == 2 and profiles[0] == profiles[1]:
                identity, epoch = profiles[0]
            observations.append({"material": material, "historical_model_id": row["model_id"],
                                 "evaluation_root": str(root), "canonical_protocol": protocol_signature(manifest) == protocol_signature(source_manifest),
                                 "checkpoint_matched": identity is not None, "checkpoint_epoch": epoch,
                                 "identity": identity, "summary": summary})
    return observations


def model_root(record):
    bindings = read_json(PROJECT / "control/mappings/evaluation-paths.json", {})
    key = str(CAMPAIGN) + "#" + record["material"] + "/" + record["model_id"]
    return Path(bindings.get("models", {}).get(key, str(CAMPAIGN / record["material"] / "models" / record["model_id"])))


def machine_root():
    root = PROJECT / "control/evaluations" / CAMPAIGN.name
    root.mkdir(parents=True, exist_ok=True)
    return root


def execution_tasks():
    """Return only models that still require inference; reused rows are read-only."""
    return [record for record in read_json(CAMPAIGN / "tasks.json", [])
            if record.get("status") != "reused"]


def state_root(record):
    root = machine_root() / record["material"] / record["model_id"]
    root.mkdir(parents=True, exist_ok=True)
    return root


def summary_root():
    root = PROJECT / "results/summaries" / CAMPAIGN.name
    root.mkdir(parents=True, exist_ok=True)
    return root


def execution_record(record):
    # Reused evaluations read their historical result only; the original
    # checkpoint may be unavailable even though the recorded result is valid.
    if record.get("status") == "reused":
        return dict(record)
    registry = read_json(PROJECT / "control/mappings/models.json", {})
    key = record["material"] + "/" + record["model_id"]
    binding = registry.get("models", {}).get(key, {})
    if binding.get("status") != "verified":
        raise RuntimeError(f"Checkpoint identity not verified/available: {key}")
    if binding["checkpoint_epoch"] != record["checkpoint_epoch"]:
        raise RuntimeError(f"Frozen paired epoch changed: {key}")
    return {**record, "model_path": binding["model_path"], "checkpoint_sha256": binding["checkpoint_sha256"]}


def prepare_model(record, source_manifest):
    root = model_root(record)
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(source_manifest))
    for profile in ("zero", "perturbations"):
        inputs = root / "inputs" / profile
        inputs.mkdir(parents=True, exist_ok=True)
        graph = inputs / "graph"
        source = source_root(record["material"]) / "inputs" / profile / "graph"
        if not graph.exists():
            graph.symlink_to(source.resolve(), target_is_directory=True)
        item = manifest["profiles"][profile]
        item["input_dir"] = str(inputs)
        item["graph_path"] = str(graph / Path(item["graph_path"]).name)
    write_json(root / "manifest.json", manifest)
    write_json(root / "model.json", record)


def plan():
    from evaluation.basis_size_metrics import formal_summary
    if (CAMPAIGN / "plan.json").is_file():
        print("Existing frozen plan retained")
        report()
        return len(read_json(CAMPAIGN / "tasks.json", []))
    queue = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%j"], check=True, capture_output=True, text=True).stdout
    if "all-trained-eval" in queue:
        raise RuntimeError("Cannot replace the frozen task list while its evaluation array is active")
    records, excluded = inventory()
    observations, manifests = [], {}
    for material in ("CrI3", "NiBr2"):
        manifests[material] = read_json(source_root(material) / "manifest.json")
        if not manifests[material]:
            raise RuntimeError(f"Missing canonical protocol for {material}")
        observations.extend(historical_evaluations(material, manifests[material]))
    for record in records:
        identity = checkpoint_identity(Path(record["model_path"]), record["checkpoint_epoch"])
        reusable = [o for o in observations if o["material"] == record["material"]
                    and o["canonical_protocol"] and o["identity"] == identity
                    and all(k in o["summary"] for k in ("mean", "median", "p90", "worst", "worst_structure"))]
        existing = read_json(model_root(record) / "status.json", {})
        if existing.get("status") == "completed" and formal_summary(model_root(record), record["model_id"]):
            record.update(existing)
        elif reusable:
            chosen = reusable[-1]
            record.update(status="reused", evaluation_root=chosen["evaluation_root"],
                          evaluation_model_id=chosen["historical_model_id"], taylor=chosen["summary"])
        else:
            record["status"] = "needs_evaluation"
        prepare_model(record, manifests[record["material"]])
    public_observations = [{key: value for key, value in o.items() if key != "identity"} for o in observations]
    write_json(CAMPAIGN / "plan.json", {"scope": "all_completed_checkpoints", "accuracy_gate_filters_evaluation": False,
                                       "records": records, "excluded": excluded, "historical_observations": public_observations})
    tasks = [record for record in records if record["status"] != "completed"]
    write_json(CAMPAIGN / "tasks.json", tasks)
    report()
    return len(tasks)


def score_module(record, root):
    os.environ.update(SMOOTHNESS_EVALUATION_ROOT=str(root), XDEEPH_DATA_ROOT=str(PROJECT / "runs"),
                      XDEEPH_RESULTS_ROOT=str(PROJECT / "runs"), SMOOTHNESS_SKIP_ACCURACY_GATE="1",
                      SMOOTHNESS_SKIP_INDEX_REFRESH="1")
    score = load_tool("score")
    score.run_metadata = lambda material, model_id: {"basis_type": record["basis_type"], "basis_num": record["basis_num"],
                                                   "budget": record["budget"], "val_mae": record["validation_mae"],
                                                   "backbone_run": record["backbone"], "runtime_id": record["source"]}
    return score


def response_curves(record, root, score):
    import numpy as np
    from evaluation.basis_size_metrics import statistics
    state_path = root / "jobs" / record["evaluation_model_id"] / "streaming-state.json"
    if state_path.is_file():
        state = read_json(state_path, {})
        curves = state.get("response_curves", [])
        summary = {partition: statistics([r["amplitude"] for r in curves if r["partition"] == partition])
                   for partition in ("full", "onsite", "hopping")}
        for partition in summary:
            values = [r for r in curves if r["partition"] == partition]
            if values:
                summary[partition]["worst_structure"] = max(values, key=lambda r: r["amplitude"])["structure_id"]
        return curves, summary
    manifest = read_json(root / "manifest.json")
    curves = []
    for structure in manifest["structures"]:
        sid = structure["structure_id"]
        zero = next(r for r in manifest["profiles"]["zero"]["records"] if r["source_id"] == sid)
        selected = [(i, r) for i, r in enumerate(manifest["profiles"]["perturbations"]["records"])
                    if r["source_id"] == sid and r["direction"] in {"tangent_1", "tangent_2"}]
        edge_index, edge_attr, edge_key, shape_mask, mask = score.profile_geometry(manifest, "perturbations", selected[0][0])
        parts = score.partitions(edge_index, edge_attr, edge_key)
        parts = {"full": parts["full_canonical"], "onsite": parts["onsite"],
                 "hopping": parts["full_canonical"] & ~parts["onsite"]}
        center = score.unpack(score.output_h5(root, record["evaluation_model_id"], "zero", zero["state_id"]), shape_mask, edge_key)
        for _, item in selected:
            value = score.unpack(score.output_h5(root, record["evaluation_model_id"], "perturbations", item["state_id"]), shape_mask, edge_key)
            for partition, edges in parts.items():
                curves.append({"structure_id": sid, "direction": item["direction"],
                               "angle_deg": item["sign"] * math.degrees(abs(item["rotation_angle"])), "partition": partition,
                               "amplitude": float(np.linalg.norm(score.masked(value - center, shape_mask & mask, edges)))})
    summary = {partition: statistics([r["amplitude"] for r in curves if r["partition"] == partition])
               for partition in ("full", "onsite", "hopping")}
    for partition in summary:
        summary[partition]["worst_structure"] = max((r for r in curves if r["partition"] == partition), key=lambda r: r["amplitude"])["structure_id"]
    return curves, summary


def inference_configs(record, structure_id=None):
    import tomli_w
    root = model_root(record)
    score_module(record, root)
    infer = load_tool("infer")
    manifest = read_json(root / "manifest.json")
    model = infer.compatible_model(record["material"], record["model_id"], Path(record["model_path"]))
    paths = {}
    for profile in ("zero", "perturbations"):
        infer.preflight_profile(read_json(root / "manifest.json"), record["material"], profile)
        output = root / "jobs" / record["model_id"] / profile / "outputs"
        output.mkdir(parents=True, exist_ok=True)
        inputs_dir = root / "inputs" / profile
        dataset = manifest["profiles"][profile]["dataset_name"]
        if structure_id is not None:
            import re
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(structure_id))
            directory = root / "jobs" / record["model_id"] / profile / f"structure-{slug}"
            source_graph = Path(manifest["profiles"][profile]["graph_path"])
            graph = directory / "inputs" / "graph" / source_graph.name
            if not graph.exists():
                infer = load_tool("infer")
                selected = infer.structure_records(manifest, profile, structure_id)
                infer.slice_graph_cache(source_graph, graph, [index for index, _ in selected],
                                        [str(row["state_id"]) for _, row in selected])
            inputs_dir = graph.parent.parent
        else:
            directory = root / "jobs" / record["model_id"] / profile
        directory.mkdir(parents=True, exist_ok=True)
        config = tomllib.loads(infer.config_text(record["material"], record["model_id"], profile, output, model,
                                                inputs_dir=inputs_dir, dataset=dataset))
        config["model"]["load_model_epoch"] = record["checkpoint_epoch"]
        path = directory / "config.toml"
        path.write_text(tomli_w.dumps(config))
        cache = PROJECT / 'tmp/all-trained-evaluation/jax' / record['model_id'] / profile
        cache.mkdir(parents=True, exist_ok=True)
        native_cache = root / 'inputs' / profile / '.jax_jit_cache'
        if not native_cache.exists():
            native_cache.symlink_to(cache, target_is_directory=True)
        paths[profile] = path
    return paths


def validate():
    checks = []
    for frozen_record in read_json(CAMPAIGN / "tasks.json"):
        record = execution_record(frozen_record)
        if record["status"] == "reused":
            continue
        configs = inference_configs(record)
        response = subprocess.run(["/share/lws/environments/deeph/bin/deeph", "infer", "--dry-run", str(configs["zero"])], capture_output=True, text=True)
        log = state_root(record) / "inference-preflight.log"
        log.write_text(response.stdout + response.stderr)
        checks.append({"model_id": record["model_id"], "returncode": response.returncode, "log": str(log)})
        write_json(machine_root() / "inference-preflight.json", checks)
        if response.returncode:
            raise RuntimeError(f"Inference dry-run failed for {record['model_id']}: {log}")
        print("validated", record["model_id"], flush=True)


def evaluate(index):
    record = execution_tasks()[index]
    locks = PROJECT / 'control/locks' / CAMPAIGN.name
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (record['material'] + '-' + record['model_id'] + '.lock')).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _evaluate(index)


def _evaluate(index):
    from evaluation.basis_size_metrics import formal_summary
    from run_management.experiment_manager import check_storage
    record = execution_record(execution_tasks()[index])
    from evaluation.v3_gated_evaluation import checkpoint_digest
    if checkpoint_digest(Path(record["model_path"]), record["checkpoint_epoch"]) != record["checkpoint_sha256"]:
        raise RuntimeError("Retained checkpoint identity changed")
    root = model_root(record)
    status = read_json(state_root(record) / "status.json", {})
    if status.get("status") == "completed":
        return
    preflight = check_storage(PROJECT)
    write_json(state_root(record) / "preflight.json", preflight)
    if not preflight["submit_allowed"]:
        raise RuntimeError("Shared filesystem storage preflight failed")
    try:
        if record["status"] == "reused":
            original = Path(record["evaluation_root"])
            score = score_module(record, original)
            curves, response = response_curves(record, original, score)
            taylor = record["taylor"]
        else:
            score = score_module(record, root)
            manifest = read_json(root / "manifest.json")
            state = score.load_streaming_state(root, record["model_id"], manifest)
            infer_tool = load_tool("infer")
            for structure_id in [str(item["structure_id"]) for item in manifest["structures"]]:
                if structure_id in {str(value) for value in state["processed_structures"]}:
                    continue
                configs = inference_configs(record, structure_id=structure_id)
                for profile in ("zero", "perturbations"):
                    expected = {str(row["state_id"]) for row in manifest["profiles"][profile]["records"]
                                if str(row["source_id"]) == structure_id}
                    found = {key for key in score.prediction_index(root, record["model_id"], profile) if key in expected}
                    if found != expected:
                        with (configs[profile].parent / "inference.log").open("a") as log:
                            subprocess.run([PYTHON, str(PROJECT / "code/evaluation/basis_size_infer.py"), str(configs[profile])], check=True, stdout=log, stderr=subprocess.STDOUT)
                    if profile == "zero":
                        score.evaluate_zero_structure(root, manifest, record["model_id"], structure_id)
                score.accumulate_structure(root, manifest, record["model_id"], structure_id)
                zero_ids = [str(row["state_id"]) for row in manifest["profiles"]["zero"]["records"] if str(row["source_id"]) == structure_id]
                perturb_ids = [str(row["state_id"]) for row in manifest["profiles"]["perturbations"]["records"] if str(row["source_id"]) == structure_id]
                score.cleanup_structure_outputs(root, record["model_id"], "zero", zero_ids)
                score.cleanup_structure_outputs(root, record["model_id"], "perturbations", perturb_ids)
                for path in configs.values():
                    infer_tool.cleanup_structure_cache(path.parent)
                state = score.load_streaming_state(root, record["model_id"], manifest)
            score.finalize_streaming(record["material"], record["model_id"], accuracy_tolerance=0.20)
            taylor = formal_summary(root, record["model_id"])
            if not all(key in taylor for key in ("mean", "median", "p90", "worst", "worst_structure")):
                raise RuntimeError("Incomplete formal Taylor statistics")
            record.update(evaluation_root=str(root), evaluation_model_id=record["model_id"])
            curves, response = response_curves(record, root, score)
        write_json(root / "directional-response.json", {"sampling": "formal tangent perturbations at fixed magnetic magnitude",
                                                       "curves": curves, "summary": response})
        write_json(state_root(record) / "status.json", {"status": "completed", "reused_formal": record["status"] == "reused",
                                          "evaluation_root": record["evaluation_root"], "evaluation_model_id": record["evaluation_model_id"],
                                          "taylor": taylor, "response": response})
    except Exception as error:
        write_json(state_root(record) / "status.json", {"status": "failed", "error": str(error)})
        raise


def report():
    from evaluation.basis_size_metrics import finite
    plan = read_json(CAMPAIGN / "plan.json")
    result = []
    for record in plan["records"]:
        row = dict(record)
        row.update(read_json(state_root(record) / "status.json", {}))
        if row.get("taylor", {}).get("mean") is not None and row["status"] != "completed":
            row["formal_status"] = "reused"
        elif row["status"] == "completed":
            row["formal_status"] = "completed"
        else:
            row["formal_status"] = "pending"
        for key, value in row.get("taylor", {}).items():
            row["directional_taylor_residual_" + key] = value
        result.append(row)
    groups = defaultdict(list)
    for row in result:
        groups[(row["material"], row["stage"], row["budget"], row["source"])].append(row)
    for group in groups.values():
        best = min((r["validation_mae"] for r in group if finite(r["validation_mae"]) is not None), default=None)
        for row in group:
            row.update(best_mae=best, accuracy_gate=best * 1.20 if best is not None else None,
                       accuracy_gate_pass=row["validation_mae"] <= best * 1.20 if best is not None and row["validation_mae"] is not None else None)
    write_json(summary_root() / "summary.json", {"records": result, "excluded": plan["excluded"],
                                          "counts": {m: dict(Counter(r["status"] for r in result if r["material"] == m)) for m in ("CrI3", "NiBr2")},
                                          "ranking": "No global ranking; stratify by material, stage, budget, source and controlled configuration."})
    write_csv(summary_root() / "summary.csv", result)
    write_csv(summary_root() / "historical-observations.csv", plan["historical_observations"])
    lines = ["# All trained checkpoint evaluation", "", "Every completed checkpoint is eligible for measurement, regardless of accuracy gate.",
             "Formal metric: unchanged se-taylor-v1. Materials and protocols are analyzed separately.",
             "Response amplitudes use the existing fixed-magnitude tangent samples; they are diagnostic, not an objective.", "",
             "| Material | Checkpoints | Formal available | Full/onsite/hopping response available | Pending/failed |", "|---|---:|---:|---:|---:|"]
    for material in ("CrI3", "NiBr2"):
        subset = [r for r in result if r["material"] == material]
        available = sum(r["formal_status"] in {"completed", "reused"} for r in subset)
        response = sum(bool(r.get("response")) for r in subset)
        lines.append(f"| {material} | {len(subset)} | {available} | {response} | {len(subset)-response} |")
    lines.extend(["", "## Models", "", "| Material | Model | Basis | Budget | Validation MAE | Formal evaluation |", "|---|---|---|---:|---:|---|"])
    lines.extend(f"| {r['material']} | {r['model_id']} | {r['basis_type']} {r['absolute_basis_num']} | {r['budget']} | {r['validation_mae']} | {r['formal_status']} |" for r in result)
    (summary_root() / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(read_json(summary_root() / "summary.json")["counts"]))


def submit():
    from run_management.experiment_manager import benchmark_script, check_storage
    tasks = execution_tasks()
    if not tasks:
        return
    checked_inference = read_json(machine_root() / "inference-preflight.json", [])
    expected = {r["model_id"] for r in tasks if r["status"] != "reused"}
    passed = {r["model_id"] for r in checked_inference if r["returncode"] == 0}
    if not expected <= passed:
        raise RuntimeError("Run validate before submitting: inference preflight is incomplete")
    queue = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], check=True, capture_output=True, text=True).stdout
    if any("|all-trained-eval" in line for line in queue.splitlines()):
        print("Existing all-trained-eval array reused")
        return
    preflight = check_storage(PROJECT)
    write_json(machine_root() / "preflight.json", preflight)
    if not preflight["submit_allowed"]:
        raise RuntimeError("Shared filesystem storage preflight failed")
    report_command = shlex.join([PYTHON, str(Path(__file__).resolve()), "report"])
    command = f"export XDG_CACHE_HOME=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/cache MPLCONFIGDIR=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/mpl\nexport JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/jax PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/pycache\nexport JAX_ENABLE_COMPILATION_CACHE=false\ntrap '{report_command}' EXIT\nif command -v module >/dev/null 2>&1; then module load cuda/12.9; fi\n{shlex.join([PYTHON, str(Path(__file__).resolve()), 'evaluate'])} --index \"$SLURM_ARRAY_TASK_ID\""
    text = benchmark_script(machine_root(), "all", "trained-eval", "qdd10nb24a10g1", command)
    text = re.sub(r"#SBATCH --job-name=.*", "#SBATCH --job-name=all-trained-eval", text)
    text = re.sub(r"#SBATCH --time=.*", "#SBATCH --time=04:00:00", text)
    text = text.replace("set -euo pipefail", f"#SBATCH --array=0-{len(tasks)-1}%1\nset -euo pipefail")
    path = machine_root() / "submit.sh"
    path.write_text(text)
    for required in ("--partition=gpu", "--nodelist=qdd10nb24a10g1", "--gres=gpu:1", "--output=/share/lws/slurm/%x-%j.out", "--error=/share/lws/slurm/%x-%j.err"):
        if required not in text:
            raise RuntimeError("Missing Slurm requirement: " + required)
    if "/home/lws" in text:
        raise RuntimeError("Non-share output in script")
    checked = subprocess.run(["sbatch", "--test-only", str(path)], capture_output=True, text=True)
    write_json(machine_root() / "slurm-preflight.json", {"returncode": checked.returncode, "stdout": checked.stdout, "stderr": checked.stderr})
    checked.check_returncode()
    # Wait behind current evaluation work; never cancel or modify parent jobs.
    active_ids = [line.split("|", 1)[0] for line in queue.splitlines()]
    command = ["sbatch", "--parsable"]
    if active_ids:
        command.append("--dependency=afterany:" + ":".join(active_ids))
    command.append(str(path))
    job_id = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]
    write_json(machine_root() / "submission.json", {"job_id": job_id, "tasks": len(tasks), "concurrency": 1, "waits_for": active_ids})
    print(json.dumps(read_json(machine_root() / "submission.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "validate", "evaluate", "report", "submit"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        print("Tasks:", plan())
    elif args.command == "validate":
        validate()
    elif args.command == "evaluate":
        if args.index is None:
            parser.error("evaluate requires --index")
        evaluate(args.index)
    elif args.command == "report":
        report()
    else:
        submit()


if __name__ == "__main__":
    main()
