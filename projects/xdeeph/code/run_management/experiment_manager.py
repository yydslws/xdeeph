#!/usr/bin/env python3
"""Manage experiment run records, update job status and build summary tables.

JSON holds the run records; ``summary`` builds CSV and Markdown tables.
Training files and evaluation measurements stay in their existing locations.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 on the login shell
    import tomli as tomllib  # type: ignore[no-redef]
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from common.basis_semantics import effective_basis_num
except ImportError:  # pragma: no cover - allows copying this file alone
    def effective_basis_num(basis_type: str, value: object = 0) -> int:
        number = int(value)
        return 128 if basis_type == "gaussian" and number == 0 else number


SCHEMA_VERSION = "xdeeph-lifecycle-v1"
GATE_FACTOR = 1.20
BASIS_SIZE_EXPERIMENT_TYPE = "basis_capacity_scan"
BASIS_SIZE_HYPOTHESIS = "Increasing basis size may improve accuracy but affect directional smoothness."
BASIS_SIZE_RUN_PLAN_RELATIVE = Path("experiments/basis-size-comparison-20260929/manifest.json")
BASIS_SIZE_GRID = {
    "gaussian": {"n96": 96, "default128": 0, "n160": 160},
    "bessel": {"n12": 12, "n16": 16, "n20": 20},
}
CANONICAL_BASIS_MATERIALS = ("CrI3", "NiBr2")
CANONICAL_BASIS_STAGES = ("short", "long")
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}
BENCHMARK_PROTOCOL_ID = "directional-response-v1"
EVALUATION_SCHEMA_VERSION = "xdeeph-directional-evaluation-v1"


def project_root() -> Path:
    return Path(os.environ.get("XDEEPH_PROJECT_ROOT", "/share/lws/projects/xdeeph"))


def store_root(root: Path | None = None) -> Path:
    return (root or project_root()) / "control"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def run_type(row: dict[str, Any]) -> str:
    explicit = str(row.get("run_type", "")).lower()
    if explicit in {"short", "long"}:
        return explicit
    stage = str(row.get("stage", "")).lower()
    if stage in {"short", "basis-short"}:
        return "short"
    budget = number(row.get("budget"))
    return "long" if stage == "long" or "long" in str(row.get("run_id", "")).lower() or (budget is not None and budget > 50000) else "short"


def display_name(row: dict[str, Any]) -> str:
    existing = str(row.get("display_name", ""))
    if existing:
        return existing
    family = str(row.get("basis_type", "unknown"))
    raw = row.get("basis_num", "")
    try:
        effective = effective_basis_num(family, raw)
        basis = f"{family}-basis{effective}"
    except (TypeError, ValueError):
        basis = f"{family}-basis-unknown"
    run_id = str(row.get("run_id", "run"))
    suffix = "-long" if run_type(row) == "long" and not run_id.endswith("-long") else ""
    return f"{basis}{suffix}"


def basis_fields(row: dict[str, Any]) -> dict[str, Any]:
    family = str(row.get("basis_type", "")).strip() or "unknown"
    raw = row.get("basis_num", "")
    try:
        raw_num = int(raw)
        if family not in {"gaussian", "bessel"} or raw_num < 0 or (family == "bessel" and raw_num == 0):
            raise ValueError("unresolved basis")
        effective = effective_basis_num(family, raw_num)
    except (TypeError, ValueError):
        raw_num, effective = None, None
    return {
        "basis_type": family,
        "basis_num": raw_num,
        "absolute_basis_num": effective,
        "effective_basis_num": effective,
        "basis_num_status": "resolved" if effective is not None else "unknown",
    }


def experiment_path(root: Path, experiment_id: str) -> Path:
    aliases = read_json(root / "control/mappings/experiment-id-aliases.json", {})
    directory = aliases.get(experiment_id, experiment_id)
    return root / "experiments" / directory / "experiment.json"


def run_path(root: Path, material: str, run_id: str) -> Path:
    safe_material = material.replace("/", "_")
    safe_run = run_id.replace("/", "_")
    return store_root(root) / "runs" / safe_material / f"{safe_run}.json"


def evaluation_path(root: Path, evaluation_id: str) -> Path:
    safe_id = evaluation_id.replace("/", "_")
    return root / "experiments" / safe_id / "experiment.json"


def create_evaluation_experiment(root: Path, evaluation_id: str, *, material: str,
                                 name: str, hypothesis: str,
                                 protocol: str = BENCHMARK_PROTOCOL_ID) -> dict[str, Any]:
    """Create an idempotent evaluation experiment without touching model data."""
    path = evaluation_path(root, evaluation_id)
    existing = read_json(path)
    if existing:
        expected = {"material": material, "hypothesis": hypothesis,
                    "benchmark_protocol": protocol}
        for key, value in expected.items():
            if existing.get(key) != value:
                raise RuntimeError(f"Existing evaluation differs: {path} ({key})")
        return existing
    record = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "evaluation_name": name,
        "kind": "directional_benchmark",
        "material": material,
        "hypothesis": hypothesis,
        "benchmark_protocol": protocol,
        "core_checkpoints": [],
        "exploratory_checkpoints": [],
        "metrics": {
            "formal": ["validation_mae", "directional_taylor_residual"],
            "analysis": ["response_amplitude", "derivative_consistency", "interpolation_error", "full_rotation_curve", "onsite_hopping_decomposition"],
            "diagnostic": ["radial_response", "radial_reliability", "block_metadata"],
        },
        "status": "created",
        "conclusion": "",
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }
    write_json(path, record)
    return record


def load_evaluation(root: Path, evaluation_id: str) -> dict[str, Any]:
    record = read_json(evaluation_path(root, evaluation_id))
    if not record:
        raise RuntimeError(f"Evaluation experiment does not exist: {evaluation_id}")
    state = read_json(store_root(root) / "evaluations" / evaluation_id / "state.json", {})
    bindings = read_json(store_root(root) / "mappings/evaluations" / (evaluation_id + ".json"), {})
    record.update(state)
    for key in ("core_checkpoints", "exploratory_checkpoints"):
        record[key] = [{**entry, **bindings.get(entry["material"] + "/" + entry["run_id"], {})}
                       for entry in record.get(key, [])]
    return record


def register_checkpoint(root: Path, *, evaluation_id: str, material: str,
                        run_id: str, checkpoint: str = "",
                        set_name: str = "core") -> dict[str, Any]:
    if set_name not in {"core", "exploratory"}:
        raise ValueError("set_name must be core or exploratory")
    evaluation = read_json(evaluation_path(root, evaluation_id), {})
    if not evaluation:
        raise RuntimeError(f"Evaluation experiment does not exist: {evaluation_id}")
    if evaluation.get("material") != material:
        raise RuntimeError("Evaluation material does not match checkpoint material")
    run = read_json(run_path(root, material, run_id), {})
    resolved = checkpoint or str(run.get("training", {}).get("checkpoint_path", ""))
    if not resolved:
        raise RuntimeError(f"No checkpoint path recorded for {material}/{run_id}")
    entry = {"material": material, "run_id": run_id,
             "display_name": run.get("display_name", run_id), "set": set_name}
    key = "core_checkpoints" if set_name == "core" else "exploratory_checkpoints"
    items = evaluation.setdefault(key, [])
    existing = next((item for item in items if item.get("run_id") == run_id), None)
    if existing and existing != entry:
        raise RuntimeError(f"Checkpoint registration differs for {material}/{run_id}")
    if existing is None:
        items.append(entry)
    binding_path = store_root(root) / "mappings/evaluations" / (evaluation_id + ".json")
    bindings = read_json(binding_path, {})
    bindings[material + "/" + run_id] = {"checkpoint_path": resolved}
    write_json(binding_path, bindings)
    evaluation["updated_at"] = utc_now()
    write_json(evaluation_path(root, evaluation_id), evaluation)
    return load_evaluation(root, evaluation_id)


def create_experiment(root: Path, experiment_id: str, *, material: str, name: str, hypothesis: str,
                      controlled: list[str], changed: str | list[str], run_type_value: str = "",
                      experiment_type: str = "", stage: str = "") -> dict[str, Any]:
    if run_type_value and run_type_value not in {"short", "long"}:
        raise ValueError("run_type must be short or long")
    if experiment_type == BASIS_SIZE_EXPERIMENT_TYPE:
        hypothesis = BASIS_SIZE_HYPOTHESIS
        controlled = ["backbone", "optimizer", "batch", "blocks", "training budget"]
        changed = ["basis_type", "basis_num"]
    path = experiment_path(root, experiment_id)
    existing = read_json(path)
    if existing:
        expected = {"material": material, "experiment_name": name, "hypothesis": hypothesis,
                    "controlled_variables": controlled,
                    "changed_variables": changed if isinstance(changed, list) else [changed]}
        for key, value in expected.items():
            actual = existing.get(key)
            if key == "experiment_name":
                actual = actual or existing.get("name")
            if key == "changed_variables" and actual is None:
                actual = [existing.get("changed_variable", "")]
            if actual != value:
                raise RuntimeError(f"Existing experiment differs: {path} ({key})")
        return existing
    changed_variables = changed if isinstance(changed, list) else [changed]
    record = {
        "schema_version": SCHEMA_VERSION, "experiment_id": experiment_id,
        "experiment_name": name, "material": material, "hypothesis": hypothesis,
        "controlled_variables": controlled, "changed_variables": changed_variables,
        "changed_variable": changed_variables[0] if len(changed_variables) == 1 else "",
        "experiment_type": experiment_type or "generic", "stage": stage or (run_type_value or "mixed"),
        "run_type": run_type_value or "mixed", "included_runs": [],
        "main_observation": "", "current_conclusion": "", "conclusion": "", "confidence": "",
        "recommended_next_experiment": "", "created_at": utc_now(), "updated_at": utc_now(),
    }
    write_json(path, record)
    return record


def load_experiments(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted((root / "experiments").glob("*/experiment.json")):
        record = read_json(path, {})
        if record.get("experiment_id"):
            result[record["experiment_id"]] = record
        for member_id, scope in record.get("material_scopes", {}).items():
            result[member_id] = {**record, **scope, "experiment_id": member_id,
                                 "parent_experiment_id": record["experiment_id"]}
    return result


def find_config(root: Path, material: str, run_id: str) -> Path | None:
    candidates = [root / "runs" / material / run_id / "config.toml",
                  root / "runs" / material / "runs-v3" / run_id / "config.toml",
                  root / "runs" / material / "runs" / run_id / "config.toml"]
    return next((path for path in candidates if path.is_file()), None)


def log_val_mae(run_dir: Path) -> float | None:
    logs = sorted([*run_dir.glob("outputs/*/deepx.log"), *run_dir.glob("logs/slurm-*.out")],
                  key=lambda p: p.stat().st_mtime_ns)
    values: list[float] = []
    pattern = re.compile(r"(?:Val-Loss|val_mae|Validation MAE)\D*([0-9.eE+-]+)", re.I)
    for log in logs:
        for match in pattern.finditer(log.read_text(encoding="utf-8", errors="replace")):
            value = number(match.group(1))
            if value is not None:
                values.append(value)
    return min(values) if values else None


def training_state(run_dir: Path, indexed_status: str = "") -> str:
    logs = sorted(run_dir.glob("outputs/*/deepx.log"), key=lambda p: p.stat().st_mtime_ns)
    if indexed_status == "done":
        return "completed"
    if any(re.search(r"\[done\] Training completed!|Use-Best-Epoch.*Test-Loss", p.read_text(encoding="utf-8", errors="replace")) for p in logs):
        return "completed"
    if valid_checkpoint(run_dir):
        return "checkpoint"
    if indexed_status in {"failed", "cancelled", "running", "pending"}:
        return indexed_status
    return "registered"


def valid_checkpoint(run_dir: Path) -> bool:
    for model in run_dir.glob("outputs/*/model"):
        params = {path.name for path in (model / "params/best.pytree").glob("epoch_*") if not path.name.endswith(".orbax-checkpoint-tmp")}
        states = {path.name for path in (model / "states/best.pytree").glob("epoch_*") if not path.name.endswith(".orbax-checkpoint-tmp")}
        if params & states:
            return True
    return False


def evaluation_summary(row: dict[str, str]) -> dict[str, Any]:
    response = {"status": "unavailable", "full": None, "onsite": None, "hopping": None,
                "orbital_pair": "unavailable", "spin_block": "unavailable", "details_path": ""}
    for key in ("response_full", "response_onsite", "response_hopping", "response_details_path"):
        if row.get(key):
            response[{"response_full": "full", "response_onsite": "onsite", "response_hopping": "hopping", "response_details_path": "details_path"}[key]] = number(row[key]) if key != "response_details_path" else row[key]
    if any(response[key] is not None for key in ("full", "onsite", "hopping")):
        response["status"] = "available"
    return response


def migrate_row(root: Path, row: dict[str, str], source: str, evaluation: dict[str, str] | None = None) -> dict[str, Any]:
    evaluation = evaluation or {}
    material, run_id = row.get("material", "unknown"), row.get("run_id", "")
    config_path = find_config(root, material, run_id)
    config: dict[str, Any] = {}
    if config_path:
        try:
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            config = {}
    advanced = config.get("model", {}).get("advanced", {})
    scheduler = config.get("process", {}).get("train", {}).get("scheduler", {})
    merged = dict(row)
    merged.update({k: v for k, v in advanced.items() if k in {"basis_type", "basis_num", "num_blocks", "net_irreps"} and row.get(k) in (None, "")})
    metadata_root = root / "runs" / material / "runs-v3" / run_id
    if merged.get("basis_num") in (None, ""):
        for metadata_path in sorted(metadata_root.glob("outputs/*/model/variables.json")):
            metadata = read_json(metadata_path, {})
            for key in ("basis_num", "basis_type"):
                if merged.get(key) in (None, "") and key in metadata:
                    merged[key] = metadata[key]
    if merged.get("budget") in (None, ""):
        merged["budget"] = scheduler.get("wcd_decay_steps", "")
    if str(run_id).startswith("capacity-scan-"):
        merged.setdefault("experiment_type", BASIS_SIZE_EXPERIMENT_TYPE)
    basis = basis_fields(merged)
    budget = number(merged.get("budget"))
    status = training_state(config_path.parent if config_path else Path("."), str(row.get("status", "")))
    val_mae = number(merged.get("val_mae"))
    if val_mae is None and config_path:
        val_mae = log_val_mae(config_path.parent)
    test_mae = number(row.get("test_mae"))
    if test_mae is None and config_path:
        tests = [number(value) for path in config_path.parent.glob("outputs/*/deepx.log")
                 for value in re.findall(r"Test-Loss\s+([0-9.eE+-]+)", path.read_text(encoding="utf-8", errors="replace"))]
        test_mae = tests[-1] if tests else None
    formal_taylor = number(evaluation.get("se_tangent"))
    directional_unreliable = evaluation.get("unreliable_directional_points") or ("unavailable" if evaluation.get("unreliable_points") else None)
    radial_unreliable = evaluation.get("unreliable_radial_points") or ("unavailable" if evaluation.get("unreliable_points") else None)
    record = {
        "schema_version": SCHEMA_VERSION, "material": material, "run_id": run_id,
        "display_name": display_name(merged), "experiment_id": row.get("experiment_id", "unassigned"),
        "experiment_type": row.get("experiment_type", merged.get("experiment_type", "generic")),
        "stage": run_type(merged), "run_type": run_type(merged), "basis": basis, "backbone": row.get("backbone_run") or advanced.get("net_irreps", ""),
        "batch_size": number(row.get("batch_size")) if row.get("batch_size") not in (None, "") else config.get("data", {}).get("dataloader", {}).get("batch_size"),
        "num_blocks": merged.get("num_blocks", ""),
        "learning_rate": number(row.get("lr")) if row.get("lr") not in (None, "") else config.get("process", {}).get("train", {}).get("optimizer", {}).get("init_learning_rate"),
        "budget": budget, "seed": row.get("seed") or config.get("system", {}).get("random_seed", ""),
        "training": {"status": status, "indexed_status": row.get("status", ""), "job_id": row.get("job_id", ""),
                      "best_step": row.get("best_step", ""), "config_path": str(config_path) if config_path else "",
                      "checkpoint_path": str(config_path.parent / "outputs") if config_path else ""},
        "validation": {"mae": val_mae, "test_mae": test_mae, "test_loss": number(row.get("test_loss")),
                       "best_material_mae": None, "gate_threshold": None, "accuracy_gate_pass": None},
        "evaluation": {"status": "completed" if formal_taylor is not None else "not_requested", "formal_metric": {"directional_taylor_residual": formal_taylor, "directional_taylor_residual_mean": formal_taylor},
                        "directional_reliability": {"unreliable_points": number(evaluation.get("unreliable_points")),
                            "unreliable_directional_points": directional_unreliable,
                            "unreliable_radial_points": radial_unreliable},
                        "response": evaluation_summary(evaluation),
                        "radial_diagnostic": {"response_amplitude": number(evaluation.get("radial_response_amplitude")),
                                              "snr": number(evaluation.get("radial_snr")),
                                              "taylor_residual": number(evaluation.get("se_radial"))}},
        "directional_benchmark": {"protocol_id": BENCHMARK_PROTOCOL_ID,
                                   "status": "not_requested", "evaluation_id": "", "evaluation_set": "",
                                   "manifest_path": "",
                                   "result_path": "", "job_graph_path": "",
                                   "response_summary": {}, "smoothness_summary": {},
                                   "analysis_summary": {},
                                   "block_metadata": {"status": "unavailable", "reason": "no explicit metadata recorded"},
                                   "stability": {}, "submission": "not_planned"},
        "source": {"index": source, "evaluation": evaluation.get("_source", ""), "migrated_at": utc_now()},
    }
    return record


def existing_eval_rows(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    result: dict[tuple[str, str], dict[str, str]] = {}
    result_roots = [root / "results"]
    for result_root in result_roots:
        for path in result_root.glob("*/evaluations-v3/**/results.csv"):
            material = path.parts[path.parts.index(result_root.name) + 1]
            for row in read_csv(path):
                if row.get("model_id"):
                    result[(material, row["model_id"])] = {**row, "_source": str(path)}
    return result


def ensure_basis_size_experiment(root: Path, material: str, *, stage: str = "mixed") -> dict[str, Any]:
    """Resolve the scientific scope without rewriting an existing definition."""
    experiment_id = f"{material.lower()}-capacity-scan-20260929"
    path = experiment_path(root, experiment_id)
    record = read_json(path, {})
    if record.get("material_scopes"):
        scope = record["material_scopes"].get(experiment_id, {})
        state = read_json(root / "control/status-sync/experiments" / experiment_id / "state.json", {})
        return {**record, **scope, **state, "experiment_id": experiment_id,
                "parent_experiment_id": record["experiment_id"]}
    if record:
        return record
    if root == project_root():
        raise RuntimeError(f"Basis size experiment definition missing: {path}")
    if not record:
        record = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "experiment_name": f"{material} Basis Size Comparison",
            "name": f"{material} Basis Size Comparison",
            "material": material,
            "experiment_type": BASIS_SIZE_EXPERIMENT_TYPE,
            "hypothesis": BASIS_SIZE_HYPOTHESIS,
            "controlled_variables": ["backbone", "optimizer", "batch", "blocks", "training budget"],
            "changed_variables": ["basis_type", "basis_num"],
            "changed_variable": "basis_num",
            "stage": stage,
            "run_type": stage,
            "included_runs": [],
            "conclusion": "",
            "created_at": utc_now(),
        }
    else:
        record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
        record["hypothesis"] = BASIS_SIZE_HYPOTHESIS
        record["controlled_variables"] = ["backbone", "optimizer", "batch", "blocks", "training budget"]
        record["changed_variables"] = ["basis_type", "basis_num"]
        record["changed_variable"] = "basis_num"
        record["stage"] = stage if stage != "mixed" else record.get("stage", "mixed")
        record.setdefault("conclusion", "")
    record["updated_at"] = utc_now()
    write_json(path, record)
    return record


def bind_verified_checkpoint(root: Path, record: dict[str, Any]) -> None:
    registry = read_json(store_root(root) / "mappings/models.json", {})
    models = registry.get("models", {})
    training = record["training"]
    identity = training.get("checkpoint_identity")
    candidates = [identity] if identity in models else registry.get("aliases", {}).get(
        record["material"] + "/" + record["run_id"], [])
    candidates = [key for key in candidates if models[key].get("status") == "verified"]
    if len(candidates) == 1:
        identity = candidates[0]
        training.update(checkpoint_identity=identity, checkpoint_path=models[identity]["model_path"])
        training.pop("checkpoint_binding_issue", None)
    elif len(candidates) > 1:
        training["checkpoint_binding_issue"] = {"status": "ambiguous", "identities": candidates}


def migrate_history(root: Path, material_filter: str = "") -> list[dict[str, Any]]:
    evals = existing_eval_rows(root)
    records = {(record["material"], record["run_id"]): record
               for path in sorted((store_root(root) / "runs").glob("*/*.json"))
               if (record := read_json(path, {})) and (not material_filter or record["material"] == material_filter)}
    for index in sorted((root / "code").glob("*/runs-v3.csv")):
        material = index.parent.name
        if material_filter and material != material_filter:
            continue
        for row in read_csv(index):
            run_id = row.get("run_id", "")
            if not run_id:
                continue
            stage = str(row.get("stage", "")).lower()
            if run_id.startswith("capacity-scan-"):
                stage = "long" if run_type(row) == "long" else "short"
                experiment_id = f"{material.lower()}-capacity-scan-20260929"
                ensure_basis_size_experiment(root, material, stage="mixed")
                row = {**row, "experiment_id": experiment_id, "experiment_type": BASIS_SIZE_EXPERIMENT_TYPE, "stage": stage}
            elif stage == "basis-short":
                experiment_id = f"{material.lower()}-basis-sweep-short"
                name = f"{material} basis sweep (short)"
                hypothesis = "Absolute basis capacity has a directional Taylor residual sweet spot."
                changed = "basis_num within basis family"
            elif stage == "long":
                experiment_id = f"{material.lower()}-long-comparison"
                name = f"{material} long-run comparison"
                hypothesis = "Short-run accuracy and directional behavior should be checked against long-run training."
                changed = "training budget"
            else:
                experiment_id = f"{material.lower()}-backbone-sweep"
                name = f"{material} backbone sweep"
                hypothesis = "Backbone capacity and optimization settings affect prediction error and directional smoothness."
                changed = "backbone configuration"
            if experiment_id not in load_experiments(root):
                create_experiment(root, experiment_id, material=material, name=name, hypothesis=hypothesis,
                                  controlled=["material", "data", "training protocol"], changed=changed,
                                  run_type_value=run_type(row))
            row = {**row, "experiment_id": experiment_id}
            record = migrate_row(root, row, str(index), evals.get((material, run_id)))
            old = records.get((material, run_id), {})
            for key in ("directional_benchmark", "evaluation"):
                if old.get(key) and (key != "evaluation" or not evals.get((material, run_id))):
                    record[key] = old[key]
            if old.get("experiment_id") in load_experiments(root):
                record["experiment_id"] = old["experiment_id"]
            records[(material, run_id)] = {**old, **record}
            if old.get("training", {}).get("checkpoint_identity"):
                record["training"]["checkpoint_identity"] = old["training"]["checkpoint_identity"]
            bind_verified_checkpoint(root, record)
            write_json(run_path(root, material, run_id), record)
    if basis_size_run_plan_path(root).is_file():
        materials = sorted({row["material"] for row in read_json(basis_size_run_plan_path(root))["candidates"]})
        for material in materials:
            if material_filter and material_filter != material:
                continue
            experiment = ensure_basis_size_experiment(root, material)
            for candidate in load_basis_size_candidates(root, material):
                for stage in ("short", "long"):
                    run_id = candidate["run_id"] + ("-long" if stage == "long" else "")
                    if stage == "long" and not find_config(root, material, run_id):
                        continue
                    old = records.get((material, run_id), {})
                    row = {"material": material, "run_id": run_id, "stage": stage,
                           "run_type": stage, "basis_type": candidate["basis_type"],
                           "basis_num": candidate["basis_num"], "experiment_id": experiment["experiment_id"]}
                    record = migrate_row(root, row, str(basis_size_run_plan_path(root)))
                    for key in ("evaluation", "directional_benchmark"):
                        if old.get(key):
                            record[key] = old[key]
                    record["experiment_type"] = BASIS_SIZE_EXPERIMENT_TYPE
                    record["current_capacity_candidate"] = True
                    record["source_run"] = candidate["run_id"] if stage == "long" else ""
                    records[(material, run_id)] = {**old, **record}
                    if old.get("training", {}).get("checkpoint_identity"):
                        record["training"]["checkpoint_identity"] = old["training"]["checkpoint_identity"]
                    bind_verified_checkpoint(root, record)
    return list(records.values())


def update_gate(records: list[dict[str, Any]]) -> None:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        validation = record["validation"]
        validation.update({"best_material_mae": None, "gate_threshold": None, "accuracy_gate_pass": None, "accuracy_gate": None})
        value = record["validation"].get("mae")
        if record["training"]["status"] == "completed" and value is not None:
            groups[(record["material"], record["run_type"], record.get("budget"),
                    record.get("experiment_type") == BASIS_SIZE_EXPERIMENT_TYPE,
                    record.get("current_capacity_candidate", True))].append(record)
    for group in groups.values():
        best = min(r["validation"]["mae"] for r in group)
        threshold = GATE_FACTOR * best
        for record in group:
            validation = record["validation"]
            validation["best_material_mae"] = best
            validation["gate_threshold"] = threshold
            validation["accuracy_gate_pass"] = validation["mae"] <= threshold
            validation["accuracy_gate"] = {
                "factor": GATE_FACTOR,
                "best_mae": best,
                "threshold": threshold,
                "scope": {"material": record["material"], "stage": record.get("stage", record["run_type"]), "budget": record.get("budget")},
            }
            if record["directional_benchmark"].get("status") in {"not_requested", "skipped_accuracy_gate"}:
                record["directional_benchmark"]["status"] = "eligible_pending"
            if record["evaluation"]["status"] in {"not_requested", "skipped_accuracy_gate"}:
                record["evaluation"]["status"] = "eligible_pending"


def _taylor_value(record: dict[str, Any]) -> float | None:
    formal = record.get("evaluation", {}).get("formal_metric", {})
    if formal.get("protocol_id") not in (None, "", "se-taylor-v1"):
        return None
    for key in ("directional_taylor_residual_mean", "directional_taylor_residual"):
        parsed = number(formal.get(key))
        if parsed is not None:
            return parsed
    return None


def update_pareto(records: list[dict[str, Any]]) -> None:
    """Mark material/stage/budget Pareto status without creating a composite score."""
    groups: dict[tuple[str, str, float | None], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("experiment_type") != BASIS_SIZE_EXPERIMENT_TYPE and not str(record.get("run_id", "")).startswith("capacity-scan-"):
            continue
        record["pareto_status"] = "metric_unavailable"
        basis = record.get("basis", {})
        if basis.get("basis_num_status") == "unknown":
            record["pareto_status"] = "legacy_unknown"
            continue
        if record.get("current_capacity_candidate") is False:
            continue
        validation = record.get("validation", {})
        mae = number(validation.get("mae"))
        smoothness = _taylor_value(record)
        if mae is None or smoothness is None:
            continue
        groups[(record["material"], record.get("stage", record.get("run_type", "short")), number(record.get("budget")))].append(record)
    for group in groups.values():
        for record in group:
            mae = number(record["validation"].get("mae"))
            smoothness = _taylor_value(record)
            dominated = any(
                other is not record
                and number(other["validation"].get("mae")) is not None
                and _taylor_value(other) is not None
                and number(other["validation"].get("mae")) <= mae
                and _taylor_value(other) <= smoothness
                and (number(other["validation"].get("mae")) < mae or _taylor_value(other) < smoothness)
                for other in group
            )
            record["pareto_status"] = "dominated" if dominated else "pareto"


def save_records(root: Path, records: Iterable[dict[str, Any]]) -> None:
    for record in records:
        write_json(run_path(root, record["material"], record["run_id"]), record)


def basis_size_run_plan_path(root: Path) -> Path:
    return root / BASIS_SIZE_RUN_PLAN_RELATIVE


def canonical_basis_size_keys() -> set[tuple[str, str, str, int]]:
    """Return the complete material/stage/family/effective-basis grid."""
    return {
        (material, stage, family, effective_basis_num(family, basis_num))
        for material in CANONICAL_BASIS_MATERIALS
        for stage in CANONICAL_BASIS_STAGES
        for family, entries in BASIS_SIZE_GRID.items()
        for basis_num in entries.values()
    }


def validate_canonical_basis_size_manifest(manifest: dict[str, Any]) -> None:
    """Reject manifests that do not describe exactly the 12 canonical candidates.

    The persisted basis manifest stores candidates once; short/long are the two
    stages of each candidate and therefore expand to 24 comparison rows.
    """
    candidates = manifest.get("candidates", [])
    expected_candidates = {
        (material, family, effective_basis_num(family, basis_num))
        for material in CANONICAL_BASIS_MATERIALS
        for family, entries in BASIS_SIZE_GRID.items()
        for basis_num in entries.values()
    }
    actual: list[tuple[str, str, int]] = []
    for raw in candidates:
        family = str(raw.get("family", raw.get("basis_type", "")))
        value = raw.get("basis_num")
        if value is None:
            value = BASIS_SIZE_GRID.get(family, {}).get(str(raw.get("label", "")))
        actual.append((str(raw.get("material", "")), family,
                       effective_basis_num(family, value)))
    if len(actual) != len(set(actual)):
        raise ValueError("canonical basis manifest contains duplicate candidates")
    if set(actual) != expected_candidates:
        missing = sorted(expected_candidates - set(actual))
        extra = sorted(set(actual) - expected_candidates)
        raise ValueError(f"canonical basis manifest coverage mismatch: missing={missing}, extra={extra}")


def load_basis_size_candidates(root: Path, material: str) -> list[dict[str, Any]]:
    """Load and validate only the current absolute basis size grid."""
    path = basis_size_run_plan_path(root)
    manifest = read_json(path, {})
    definition = read_json(root / "experiments/basis-size-comparison-20260929/experiment.json", {})
    if definition.get("candidates"):
        fields = ("material", "family", "label", "basis_num", "run_id")
        scientific_scope = lambda rows: [{key: row.get(key) for key in fields} for row in rows]
        if scientific_scope(definition["candidates"]) != scientific_scope(manifest.get("candidates", [])):
            raise RuntimeError("Fixed run plan disagrees with the basis size experiment members")
        manifest = {**manifest, "candidates": definition["candidates"]}
    if not manifest:
        raise RuntimeError(f"basis size run plan unavailable: {path}")
    candidates: list[dict[str, Any]] = []
    legacy_pattern = re.compile(r"(?:^|-)c(?:0p5|1|2|3|4|6)(?:-|$)")
    for raw in manifest.get("candidates", []):
        if raw.get("material") != material:
            continue
        family, label = str(raw.get("family", "")), str(raw.get("label", ""))
        expected = BASIS_SIZE_GRID.get(family, {}).get(label)
        if expected is None or raw.get("basis_num") not in (None, expected):
            raise ValueError(f"invalid basis size candidate: {raw}")
        run_id = str(raw.get("run_id", ""))
        if legacy_pattern.search(run_id) or run_id != f"capacity-scan-{family}-{label}":
            raise ValueError(f"unexpected historical basis size identity: {run_id}")
        candidates.append({**raw, "basis_type": family, "basis_num": expected,
                          "absolute_basis_num": effective_basis_num(family, expected),
                          "run_id": run_id})
    identities = [(item["basis_type"], item["absolute_basis_num"]) for item in candidates]
    if len(set(identities)) != len(identities):
        raise ValueError(f"duplicate basis size identities in {path}")
    if not candidates:
        raise ValueError(f"no basis size candidates for {material} in {path}")
    return sorted(candidates, key=lambda item: (item["basis_type"], item["absolute_basis_num"]))


def _basis_size_run_state(root: Path, material: str, run_id: str) -> str:
    from common.paths import run_directory
    run_dir = run_directory(material, run_id, root)
    if root == project_root() and shutil.which("squeue"):
        queue = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%T|%Z"], text=True, capture_output=True, check=True).stdout
        for line in queue.splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3 and parts[1] in ACTIVE_STATES and Path(parts[2]).resolve() == run_dir.resolve():
                return "existing_active"
    state = training_state(run_dir)
    if state in {"completed", "checkpoint"}:
        return state
    submission = read_json(run_dir / "submission.json", {})
    if submission.get("job_id") and str(submission.get("status", "")).lower() not in {"failed", "cancelled"}:
        if root == project_root() and shutil.which("sacct"):
            result = subprocess.run(["sacct", "-j", str(submission["job_id"]), "-X", "--noheader", "--parsable2", "--format=State"], text=True, capture_output=True, check=False)
            states = [line.split("|", 1)[0].strip().split()[0] for line in result.stdout.splitlines() if line.strip()]
            if result.returncode == 0 and states and all(state in {"FAILED", "CANCELLED"} for state in states):
                return "needs_submit"
        return "submission_unknown"
    return "needs_submit"


def basis_size_reuse(root: Path, material: str, run_id: str) -> dict[str, Any]:
    """Compare explicit configs; never infer basis size from a historical alias."""
    state = _basis_size_run_state(root, material, run_id)
    if state != "needs_submit":
        return {"status": state, "reuse_run": run_id}
    config = find_config(root, material, run_id)
    if not config:
        return {"status": state, "reuse_run": ""}
    from training.submit_basis_size_training import config_signature
    identity = config_signature(config)
    for other in sorted(config.parent.parent.glob("*/config.toml")):
        if other == config or config_signature(other) != identity:
            continue
        other_state = _basis_size_run_state(root, material, other.parent.name)
        if other_state != "needs_submit":
            return {"status": other_state, "reuse_run": other.parent.name, "equivalent_config": True}
    return {"status": state, "reuse_run": ""}


def check_storage(root: Path, *, minimum_bytes: int = 1 << 30) -> dict[str, Any]:
    """Check actual project storage; root partition usage is not a submit gate."""
    paths = [root / name for name in ("code", "runs", "results", "experiments", "tmp")]
    paths.append(Path("/share/lws/slurm") if root == project_root() else root / "slurm")
    checks: dict[str, Any] = {}
    allowed = True
    for path in paths:
        existing = path
        while not existing.exists() and existing != existing.parent:
            existing = existing.parent
        try:
            usage = shutil.disk_usage(existing)
        except OSError as exc:
            checks[str(path)] = {"status": "unavailable", "error": str(exc)}
            allowed = False
            continue
        free = usage.free
        checks[str(path)] = {"checked_path": str(existing), "free_bytes": free, "total_bytes": usage.total, "status": "ok" if free >= minimum_bytes else "insufficient"}
        if free < minimum_bytes:
            allowed = False
    return {"status": "ok" if allowed else "preflight_failed", "submit_allowed": allowed, "minimum_free_bytes": minimum_bytes, "checks": checks}


def plan_basis_size_training(root: Path, material: str, stage: str = "short", *, dry_run: bool = False) -> dict[str, Any]:
    if stage not in {"short", "long"}:
        raise ValueError("basis size stage must be short or long")
    candidates = load_basis_size_candidates(root, material)
    preflight = check_storage(root)
    plan: dict[str, Any] = {"experiment_type": BASIS_SIZE_EXPERIMENT_TYPE, "material": material, "stage": stage,
                             "manifest": str(basis_size_run_plan_path(root)), "dry_run": dry_run, "preflight": preflight, "candidates": []}
    records = {record.get("run_id"): record for record in
               (read_json(path, {}) for path in sorted((store_root(root) / "runs" / material).glob("*.json")))}
    if stage == "short":
        for candidate in candidates:
            reuse = basis_size_reuse(root, material, candidate["run_id"])
            status = reuse["status"]
            if status == "needs_submit" and not preflight["submit_allowed"]:
                status = "preflight_failed"
            plan["candidates"].append({**candidate, **reuse, "status": status,
                                      "submission_status": "planned", "script": str(root / "runs" / material / "runs-v3" / candidate["run_id"] / "submit.sh")})
        target = root / "experiments" / "basis-size-comparison-20260929" / f"short-plan-{material}.json"
    else:
        candidate_ids = {item["run_id"] for item in candidates}
        short_records = [record for record in records.values() if record and record.get("run_type") == "short" and record.get("run_id") in candidate_ids]
        update_pareto(short_records)
        selected_ids = {
            record.get("run_id") for record in short_records
            if record.get("training", {}).get("status") == "completed"
        }
        by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in short_records:
            by_family[(record.get("basis", {}).get("basis_type", ""), record.get("budget"))].append(record)
        for family_records in by_family.values():
            ordered = sorted(family_records, key=lambda item: item.get("basis", {}).get("absolute_basis_num") or 0)
            for index in range(1, len(ordered) - 1):
                for metric in (_taylor_value, lambda item: number(item["validation"].get("mae"))):
                    left, current, right = [metric(item) for item in ordered[index - 1:index + 2]]
                    if all(value is not None for value in (left, current, right)) and (current < min(left, right) or current > max(left, right)):
                        selected_ids.add(ordered[index].get("run_id"))
        selected = [record for record in short_records if record.get("run_id") in selected_ids]
        for record in selected:
            reason = "all_basis_candidates"
            run_id = str(record.get("run_id", ""))
            target_id = f"{run_id}-long"
            status = _basis_size_run_state(root, material, target_id)
            plan["candidates"].append({"source_run": run_id, "run_id": target_id,
                                       "basis_type": record.get("basis", {}).get("basis_type"),
                                       "absolute_basis_num": record.get("basis", {}).get("absolute_basis_num"),
                                       "reason": reason, "status": status})
        plan["selected_count"] = len(selected)
        plan["existing_long_runs"] = [{"run_id": record["run_id"], "source_run": record.get("source_run"),
                                        "status": _basis_size_run_state(root, material, record["run_id"])}
                                       for record in records.values() if record.get("run_type") == "long"
                                       and record["run_id"].removesuffix("-long") in candidate_ids]
        target = root / "experiments" / "basis-size-comparison-20260929" / f"long-validation-plan-{material}.json"
    write_json(target, plan)
    experiment = ensure_basis_size_experiment(root, material)
    experiment.setdefault("capacity_plans", {})[stage] = str(target)
    experiment["submission_preflight"] = preflight
    write_json(root / "control/status-sync/experiments" / experiment["experiment_id"] / "plans.json",
               {"capacity_plans": experiment["capacity_plans"], "submission_preflight": preflight})
    if stage == "long":
        combined_path = target.with_name("long-validation-plan.json")
        combined = read_json(combined_path, {"experiment_type": BASIS_SIZE_EXPERIMENT_TYPE, "materials": {}})
        combined["materials"][material] = plan
        write_json(combined_path, combined)
    plan["plan_path"] = str(target)
    return plan


def refresh_experiment_membership(root: Path, records: list[dict[str, Any]]) -> None:
    experiments = load_experiments(root)
    by_experiment: dict[str, list[str]] = defaultdict(list)
    all_records = {(r["material"], r["run_id"]): r for path in (store_root(root) / "runs").glob("*/*.json") if (r := read_json(path, {}))}
    all_records.update({(r["material"], r["run_id"]): r for r in records})
    for record in all_records.values():
        experiment_id = record.get("experiment_id", "unassigned")
        if experiment_id in experiments and record["run_id"] not in by_experiment[experiment_id]:
            by_experiment[experiment_id].append(record["run_id"])
    for experiment_id, experiment in experiments.items():
        experiment["included_runs"] = sorted(by_experiment.get(experiment_id, []))
        if experiment.get("experiment_type") == BASIS_SIZE_EXPERIMENT_TYPE:
            stages = {r["run_type"] for r in all_records.values() if r.get("experiment_id") == experiment_id}
            experiment["stage"] = next(iter(stages)) if len(stages) == 1 else "mixed"
        write_json(root / "control/status-sync/experiments" / experiment_id / "state.json",
                   {"included_runs": experiment["included_runs"],
                    "stage": experiment.get("stage", "mixed"), "updated_at": utc_now()})


def benchmark_store(root: Path) -> Path:
    return store_root(root) / "benchmarks" / BENCHMARK_PROTOCOL_ID


def benchmark_script(destination: Path, material: str, run_id: str, node: str, command: str) -> str:
    return "\n".join([
        "#!/bin/bash",
        "# xDeepH directional response benchmark job graph node",
        f"#SBATCH --job-name=xDeepH-benchmark-{material}-{run_id}",
        "#SBATCH --partition=gpu",
        f"#SBATCH --nodelist={node}",
        "#SBATCH --gres=gpu:1",
        f"#SBATCH --chdir={destination}",
        "#SBATCH --output=/share/lws/slurm/%x-%j.out",
        "#SBATCH --error=/share/lws/slurm/%x-%j.err",
        "set -euo pipefail",
        "unset JAX_PLATFORMS JAX_PLATFORM_NAME",
        "export TMPDIR=/share/lws/projects/xdeeph/tmp",
        'export TMP="$TMPDIR" TEMP="$TMPDIR"',
        'export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"',
        'export JAX_COMPILATION_CACHE_DIR="$TMPDIR/jax-cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"',
        'mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"',
        f"mkdir -p '{destination}'",
        command,
        "",
    ])


def prepare_benchmark_plans(root: Path, records: list[dict[str, Any]], *, node: str = "qdd10nb24a10g1") -> list[dict[str, Any]]:
    """Create an auditable, idempotent benchmark job graph for eligible runs."""
    base = benchmark_store(root)
    plans: list[dict[str, Any]] = []
    for record in records:
        checkpoint_text = str(record["training"].get("checkpoint_path", "")).strip()
        checkpoint_root = Path(checkpoint_text) if checkpoint_text else None
        checkpoint_ready = bool(
            checkpoint_root
            and checkpoint_root not in {Path("."), Path("/")}
            and checkpoint_root.is_dir()
            and (
                list(checkpoint_root.glob("params/best.pytree/epoch_*"))
                or list(checkpoint_root.glob("*/model/params/best.pytree/epoch_*"))
                or list(checkpoint_root.glob("**/model/params/best.pytree/epoch_*"))
            )
        )
        eligible = (record["training"]["status"] == "completed"
                    and checkpoint_ready)
        if not eligible:
            continue
        material, run_id = record["material"], record["run_id"]
        destination = base / "jobs" / material / run_id
        result_root = root / "results" / material / BENCHMARK_PROTOCOL_ID / run_id
        destination.mkdir(parents=True, exist_ok=True)
        graph_path = destination / "job-graph.json"
        graph = read_json(graph_path)
        if not graph:
            graph = {"protocol_id": BENCHMARK_PROTOCOL_ID, "material": material, "run_id": run_id,
                     "run_type": record["run_type"], "nodes": [
                         {"id": "prepare_inputs", "depends_on": [], "status": "planned"},
                         {"id": "full_rotation_infer", "depends_on": ["prepare_inputs"], "status": "planned"},
                         {"id": "local_tangent_infer", "depends_on": ["prepare_inputs"], "status": "planned"},
                         {"id": "score_and_report", "depends_on": ["full_rotation_infer", "local_tangent_infer"], "status": "planned"}],
                     "slurm": {"partition": "gpu", "nodelist": node, "gres": "gpu:1", "log_root": "/share/lws/slurm"}}
        manifest_path = result_root / "manifest.json"
        # The result manifest is written by the real input-preparation node.
        # The job graph remains the canonical plan until that node completes.
        infer_script = str(root / "code/evaluation/smoothness/infer.py")
        deeph = "/share/lws/environments/deeph/bin/deeph"
        benchmark_score = str(root / "code/evaluation/smoothness/benchmark_score.py")
        commands = {"prepare_inputs": f"/share/lws/environments/deeph/bin/python {root}/code/evaluation/smoothness/inputs.py {material} --benchmark --evaluation-root '{result_root}'",
                    "full_rotation_infer": f"export SMOOTHNESS_EVALUATION_ROOT='{result_root}' && /share/lws/environments/deeph/bin/python {infer_script} {material} {run_id} full_rotation && {deeph} infer '{result_root}/jobs/{run_id}/full_rotation/config.toml'",
                    "local_tangent_infer": f"export SMOOTHNESS_EVALUATION_ROOT='{result_root}' && /share/lws/environments/deeph/bin/python {infer_script} {material} {run_id} local_tangent && {deeph} infer '{result_root}/jobs/{run_id}/local_tangent/config.toml'",
                    "score_and_report": f"/share/lws/environments/deeph/bin/python {benchmark_score} {material} {run_id} --root '{result_root}'"}
        for node_info in graph["nodes"]:
            node_id = node_info["id"]
            script_path = destination / f"{node_id}.sh"
            expected_script = benchmark_script(destination, material, run_id, node, commands[node_id])
            if not script_path.exists() or script_path.read_text(encoding="utf-8") != expected_script:
                script_path.write_text(expected_script, encoding="utf-8")
                script_path.chmod(0o755)
            node_info["script"] = str(script_path)
        write_json(graph_path, graph)
        if root == project_root() and shutil.which("sbatch"):
            for node_info in graph["nodes"]:
                subprocess.run(["sbatch", "--test-only", node_info["script"]], check=True, capture_output=True, text=True)
        record["directional_benchmark"].update({"status": "planned", "manifest_path": str(manifest_path),
                                                  "result_path": str(result_root / "report.json"), "job_graph_path": str(graph_path),
                                                  "submission": "test_only_required"})
        plans.append(graph)
    return plans


def submit_benchmark_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Submit graph nodes topologically with Slurm afterok dependencies."""
    jobs: dict[str, str] = {}
    for node in graph["nodes"]:
        if node.get("job_id"):
            jobs[node["id"]] = str(node["job_id"])
            continue
        dependencies = [jobs[parent] for parent in node.get("depends_on", []) if parent in jobs]
        command = ["sbatch", "--parsable"]
        if dependencies:
            command.append("--dependency=afterok:" + ":".join(dependencies))
        command.append(node["script"])
        response = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
        job_id = response.split(";", 1)[0]
        if not job_id.isdigit():
            raise RuntimeError(f"Unexpected sbatch response: {response!r}")
        node["job_id"], node["status"] = job_id, "submitted"
        jobs[node["id"]] = job_id
    graph["submitted_jobs"] = jobs
    return graph


def attach_benchmark_results(root: Path, records: list[dict[str, Any]]) -> None:
    """Project completed benchmark reports back into run-level lifecycle JSON."""
    for record in records:
        result_root = root / "results" / record["material"] / BENCHMARK_PROTOCOL_ID / record["run_id"]
        if not (result_root / "report.json").is_file():
            result_root = root / "results" / record["material"] / "directional-benchmark" / record["run_id"]
        report_path = result_root / "report.json"
        if not report_path.is_file():
            continue
        try:
            read_json(report_path, {})
            response = read_json(result_root / "response-curves.json", {})
        except (OSError, json.JSONDecodeError):
            continue
        benchmark = record.setdefault("directional_benchmark", {})
        benchmark.update({"status": "completed", "result_path": str(report_path),
                          "response_summary": response.get("response_summary", {}),
                          "smoothness_summary": response.get("smoothness_summary", {}),
                          "analysis_summary": response.get("analysis_summary", {}),
                          "block_metadata": response.get("block_metadata", {"status": "unavailable"})})


def attach_basis_size_results(root: Path, records: list[dict[str, Any]]) -> None:
    from evaluation.basis_size_metrics import FORMAL_PROTOCOL, formal_summary

    for record in records:
        if record.get("experiment_type") != BASIS_SIZE_EXPERIMENT_TYPE:
            continue
        if not basis_size_run_plan_path(root).is_file():
            continue
        candidate_ids = {item["run_id"] for item in load_basis_size_candidates(root, record["material"])}
        record["current_capacity_candidate"] = record["run_id"].removesuffix("-long") in candidate_ids
        if not record["current_capacity_candidate"]:
            continue
        suffix = "-long" if record.get("run_type") == "long" else ""
        result_root = root / "results" / record["material"] / FORMAL_PROTOCOL / record["run_id"]
        if not (result_root / "manifest.json").exists():
            result_root = root / "results" / record["material"] / "evaluations-v3" / f"capacity-scan-20260929{suffix}"
        metric = formal_summary(result_root, record["run_id"])
        if metric:
            record["evaluation"].pop("capacity_failure", None)
        formal = {"protocol_id": FORMAL_PROTOCOL}
        for key in ("mean", "median", "p90", "worst", "worst_structure"):
            formal[f"directional_taylor_residual_{key}"] = metric.get(key)
        formal["directional_taylor_residual"] = metric.get("mean")
        formal["result_path"] = metric.get("result_path", str(result_root / "results.csv"))
        formal["details_path"] = metric.get("details_path", "")
        record["evaluation"]["formal_metric"] = formal
        record["evaluation"]["status"] = "completed" if metric else "metric_unavailable"


def update_job_status(root: Path, material: str = "", *, plan_benchmarks: bool = True) -> list[dict[str, Any]]:
    records = migrate_history(root, material)
    if basis_size_run_plan_path(root).is_file():
        attach_basis_size_results(root, records)
    update_gate(records)
    attach_benchmark_results(root, records)
    update_pareto(records)
    # Capacity runs reuse the existing formal scorer; no second job protocol is created.
    if plan_benchmarks:
        prepare_benchmark_plans(root, [r for r in records if r.get("experiment_type") != BASIS_SIZE_EXPERIMENT_TYPE])
    save_records(root, records)
    refresh_experiment_membership(root, records)
    return records


def run_evaluation_benchmark(root: Path, evaluation_id: str, *, set_name: str = "core",
                             submit: bool = False) -> dict[str, Any]:
    """Plan (or explicitly submit) benchmark jobs for registered checkpoints."""
    if set_name not in {"core", "exploratory", "all"}:
        raise ValueError("set_name must be core, exploratory, or all")
    evaluation = load_evaluation(root, evaluation_id)
    keys = ["core_checkpoints", "exploratory_checkpoints"] if set_name == "all" else [f"{set_name}_checkpoints"]
    selected = [entry for key in keys for entry in evaluation.get(key, [])]
    records: list[dict[str, Any]] = []
    for entry in selected:
        path = run_path(root, str(entry["material"]), str(entry["run_id"]))
        record = read_json(path)
        if not record:
            raise RuntimeError(f"Registered checkpoint has no lifecycle run: {path}")
        record = json.loads(json.dumps(record))
        record["training"]["checkpoint_path"] = entry["checkpoint_path"]
        record["directional_benchmark"]["evaluation_id"] = evaluation_id
        record["directional_benchmark"]["evaluation_set"] = entry["set"]
        records.append(record)
    plans = prepare_benchmark_plans(root, records)
    if submit:
        for graph in plans:
            submit_benchmark_graph(graph)
            write_json(Path(graph["nodes"][0]["script"]).with_name("job-graph.json"), graph)
    evaluation["status"] = "submitted" if submit and plans else "planned" if plans else "unavailable"
    evaluation["job_graphs"] = [str(benchmark_store(root) / "jobs" / graph["material"] / graph["run_id"] / "job-graph.json") for graph in plans]
    evaluation["updated_at"] = utc_now()
    write_json(store_root(root) / "evaluations" / evaluation_id / "state.json",
               {key: evaluation[key] for key in ("status", "job_graphs", "updated_at")})
    save_records(root, records)
    return {"evaluation_id": evaluation_id, "set": set_name, "plans": len(plans), "submitted": submit}


def summarize_evaluation(root: Path, evaluation_id: str) -> tuple[Path, Path, Path]:
    evaluation = load_evaluation(root, evaluation_id)
    records: list[dict[str, Any]] = []
    for key in ("core_checkpoints", "exploratory_checkpoints"):
        for entry in evaluation.get(key, []):
            record = read_json(run_path(root, str(entry["material"]), str(entry["run_id"])))
            if record:
                record = json.loads(json.dumps(record))
                record["evaluation_id"] = evaluation_id
                record["evaluation_set"] = entry["set"]
                records.append(record)
    target = root / "results/summaries/evaluations" / evaluation_id
    target.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(records)
    fields = SUMMARY_FIELDS
    csv_path = target / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    json_path = target / "summary.json"
    write_json(json_path, {"schema_version": EVALUATION_SCHEMA_VERSION, "evaluation": evaluation, "rows": rows})
    md_path = target / "summary.md"
    lines = [
        f"# Directional Evaluation: {evaluation_id}",
        "",
        f"Hypothesis: {evaluation.get('hypothesis', '')}",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join("---" for _ in fields) + "|",
    ]
    lines.extend(
        "| " + " | ".join(str(row.get(field, "")) for field in fields) + " |"
        for row in rows
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


SUMMARY_FIELDS = [
    "material",
    "stage",
    "run_id",
    "display_name",
    "experiment_id",
    "experiment_type",
    "evaluation_id",
    "evaluation_set",
    "run_type",
    "basis_type",
    "basis_num",
    "absolute_basis_num",
    "effective_basis_num",
    "basis_num_status",
    "backbone",
    "batch_size",
    "num_blocks",
    "learning_rate",
    "budget",
    "training_status",
    "validation_mae",
    "val_mae",
    "test_mae",
    "best_mae",
    "best_material_mae",
    "accuracy_gate",
    "gate_threshold",
    "accuracy_gate_pass",
    "evaluation_status",
    "benchmark_protocol",
    "benchmark_status",
    "benchmark_job_graph",
    "directional_taylor_residual",
    "directional_taylor_residual_mean",
    "directional_taylor_residual_median",
    "directional_taylor_residual_p90",
    "directional_taylor_residual_worst",
    "directional_taylor_residual_worst_structure",
    "unreliable_directional_points",
    "unreliable_radial_points",
    "response_status",
    "response_full",
    "response_onsite",
    "response_hopping",
    "directional_response_full",
    "directional_response_onsite",
    "directional_response_hopping",
    "radial_response_amplitude",
    "radial_snr",
    "radial_taylor_residual",
    "block_metadata_status",
    "analysis_derivative_consistency",
    "analysis_interpolation_error",
    "pareto_status",
    "result_path",
]


def summary_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in sorted(
        records, key=lambda r: (r["material"], r["run_type"], r["run_id"])
    ):
        validation, evaluation = (
            record.get("validation", {}),
            record.get("evaluation", {}),
        )
        response, radial = (
            evaluation.get("response", {}),
            evaluation.get("radial_diagnostic", {}),
        )
        reliability = evaluation.get("directional_reliability", {})
        row = {field: "" for field in SUMMARY_FIELDS}
        benchmark = record.get("directional_benchmark", {})
        formal = evaluation.get("formal_metric", {})
        response_summary = benchmark.get("response_summary", {})
        training = record.get("training", {})
        row.update(
            {
                "material": record["material"],
                "stage": record.get("stage", record.get("run_type", "")),
                "run_id": record["run_id"],
                "display_name": record.get("display_name", record["run_id"]),
                "experiment_id": record.get("experiment_id", ""),
                "experiment_type": record.get("experiment_type", ""),
                "evaluation_id": record.get(
                    "evaluation_id", benchmark.get("evaluation_id", "")
                ),
                "evaluation_set": record.get(
                    "evaluation_set", benchmark.get("evaluation_set", "")
                ),
                "run_type": record.get("run_type", ""),
                "basis_type": record.get("basis", {}).get("basis_type", ""),
                "basis_num": record.get("basis", {}).get("basis_num", ""),
                "absolute_basis_num": record.get("basis", {}).get(
                    "absolute_basis_num",
                    record.get("basis", {}).get("effective_basis_num", ""),
                ),
                "effective_basis_num": record.get("basis", {}).get(
                    "effective_basis_num", ""
                ),
                "basis_num_status": record.get("basis", {}).get(
                    "basis_num_status", "unknown"
                ),
                "backbone": record.get("backbone", ""),
                "batch_size": record.get("batch_size", ""),
                "num_blocks": record.get("num_blocks", ""),
                "learning_rate": record.get("learning_rate", ""),
                "budget": record.get("budget", ""),
                "training_status": training.get("status", ""),
                "validation_mae": validation.get("mae", ""),
                "val_mae": validation.get("mae", ""),
                "test_mae": validation.get("test_mae", ""),
                "best_mae": validation.get("best_material_mae", ""),
                "best_material_mae": validation.get("best_material_mae", ""),
                "accuracy_gate": validation.get("accuracy_gate", ""),
                "gate_threshold": validation.get("gate_threshold", ""),
                "accuracy_gate_pass": validation.get("accuracy_gate_pass", ""),
                "evaluation_status": evaluation.get("status", ""),
                "benchmark_protocol": benchmark.get("protocol_id", ""),
                "benchmark_status": benchmark.get("status", ""),
                "benchmark_job_graph": benchmark.get("job_graph_path", ""),
                "directional_taylor_residual": formal.get(
                    "directional_taylor_residual", ""
                ),
                "directional_taylor_residual_mean": formal.get(
                    "directional_taylor_residual_mean", ""
                ),
                "directional_taylor_residual_median": formal.get(
                    "directional_taylor_residual_median", ""
                ),
                "directional_taylor_residual_p90": formal.get(
                    "directional_taylor_residual_p90", ""
                ),
                "directional_taylor_residual_worst": formal.get(
                    "directional_taylor_residual_worst", ""
                ),
                "directional_taylor_residual_worst_structure": formal.get(
                    "directional_taylor_residual_worst_structure", ""
                ),
                "unreliable_directional_points": reliability.get(
                    "unreliable_directional_points", ""
                ),
                "unreliable_radial_points": reliability.get(
                    "unreliable_radial_points", ""
                ),
                "response_status": response.get("status", ""),
                "response_full": response.get("full", ""),
                "response_onsite": response.get("onsite", ""),
                "response_hopping": response.get("hopping", ""),
                "directional_response_full": response_summary.get(
                    "full", response_summary.get("full_rotation", "")
                ),
                "directional_response_onsite": response_summary.get("onsite", ""),
                "directional_response_hopping": response_summary.get("hopping", ""),
                "radial_response_amplitude": radial.get("response_amplitude", ""),
                "radial_snr": radial.get("snr", ""),
                "radial_taylor_residual": radial.get("taylor_residual", ""),
                "block_metadata_status": benchmark.get("block_metadata", {}).get(
                    "status", "unavailable"
                ),
                "analysis_derivative_consistency": benchmark.get(
                    "analysis_summary", {}
                ).get("derivative_consistency", ""),
                "analysis_interpolation_error": benchmark.get(
                    "analysis_summary", {}
                ).get("interpolation_error", ""),
                "pareto_status": record.get("pareto_status", ""),
                "result_path": formal.get("result_path") or benchmark.get("result_path", ""),
            }
        )
        rows.append(row)
    return rows


def basis_size_report_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        historical = "basis" in record.get("experiment_id", "") or record["run_id"].startswith("basis-")
        if record.get("experiment_type") == BASIS_SIZE_EXPERIMENT_TYPE:
            selected.append(record)
        elif historical:
            record["current_capacity_candidate"] = False
            record["pareto_status"] = "legacy_unknown" if record["basis"]["basis_num_status"] == "unknown" else "metric_unavailable"
            selected.append(record)
    return selected


def write_summary(root: Path, records: list[dict[str, Any]], *, destination: Path | None = None) -> tuple[Path, Path, Path]:
    target = destination or root / "results/summaries"
    if not target.resolve().is_relative_to((root / "results/summaries").resolve()):
        raise ValueError("Current generated summaries must stay beneath results/summaries")
    target.mkdir(parents=True, exist_ok=True)
    update_pareto(records)
    rows = summary_rows(records)
    csv_path = target / "runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader(); writer.writerows(rows)
    json_path = target / "runs.json"
    write_json(json_path, {"schema_version": SCHEMA_VERSION, "generated_at": utc_now(), "rows": rows})
    md_path = target / "README.md"
    lines = ["# xDeepH Unified Experiment Summary", "",
             "Combined result tables: results/summaries.",
             "Scientific interpretation: experiments/basis-size-comparison-20260929/results.md.",
             "Older run and campaign tables are historical snapshots.", "",
             "MAE filter: validation MAE <= 1.20 * best MAE within material + run type + budget.",
             "Accuracy-smoothness trade-off (Pareto front) uses MAE and formal mean Taylor residual.", "",
             "| " + " | ".join(SUMMARY_FIELDS) + " |", "|" + "|".join("---" for _ in SUMMARY_FIELDS) + "|"]
    lines.extend("| " + " | ".join(str(row.get(field, "")) for field in SUMMARY_FIELDS) + " |" for row in rows)
    lines.extend(["", "Short and long runs are recorded and ranked separately.", "Radial values are diagnostics only; response magnitude has no better/worse direction."])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


def register_run(root: Path, *, material: str, run_id: str, experiment_id: str, run_type_value: str = "") -> dict[str, Any]:
    if experiment_id not in load_experiments(root):
        raise RuntimeError(f"Experiment does not exist: {experiment_id}")
    path = run_path(root, material, run_id)
    existing = read_json(path)
    if existing:
        if existing.get("experiment_id") != experiment_id:
            raise RuntimeError(f"Run already belongs to {existing.get('experiment_id')}")
        return existing
    row = {"material": material, "run_id": run_id, "experiment_id": experiment_id, "run_type": run_type_value}
    record = migrate_row(root, row, "manual-registration")
    write_json(path, record)
    return record


def submit_basis_size_training(root: Path, material: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Use the existing short-training submitter after manifest planning and reuse."""
    plan = plan_basis_size_training(root, material, "short", dry_run=dry_run)
    if dry_run:
        return plan
    import training.submit_basis_size_training as scan
    scan.ROOT = root
    source = scan.SOURCE_RUNS[material]
    for item in plan["candidates"]:
        if item["status"] != "needs_submit":
            continue
        candidate = scan.Candidate(material, item.get("source_run", source), item["basis_type"], item["label"], item["basis_num"])
        try:
            target = scan.prepare(candidate)
            item["submission_result"] = scan.submit(candidate, target)
            item["submission_status"] = "submitted_or_reused"
        except (RuntimeError, subprocess.CalledProcessError, OSError) as exc:
            item["submission_status"] = "preflight_failed"
            item["preflight_error"] = str(exc)
            write_json(Path(plan["plan_path"]), plan)
            raise
        write_json(Path(plan["plan_path"]), plan)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-experiment")
    create.add_argument("experiment_id"); create.add_argument("--material", required=True); create.add_argument("--name", required=True); create.add_argument("--hypothesis", required=True); create.add_argument("--controlled", action="append", default=[]); create.add_argument("--changed", action="append", required=True); create.add_argument("--run-type", choices=("short", "long"), default=""); create.add_argument("--type", dest="experiment_type", default="")
    create.add_argument("--stage", choices=("short", "long", "mixed"), default="mixed")
    register = sub.add_parser("register-run")
    register.add_argument("--material", required=True); register.add_argument("--run-id", required=True); register.add_argument("--experiment", required=True); register.add_argument("--run-type", choices=("short", "long"), default="")
    status_parser = sub.add_parser("update-job-status", aliases=["reconcile"]); status_parser.add_argument("--material", default=""); status_parser.add_argument("--experiment-type", default="")
    benchmark_parser = sub.add_parser("benchmark-plan"); benchmark_parser.add_argument("--material", default=""); benchmark_parser.add_argument("--submit", action="store_true")
    capacity_parser = sub.add_parser("basis-size-plan", aliases=["capacity-plan"]); capacity_parser.add_argument("--material", choices=("CrI3", "NiBr2"), required=True); capacity_parser.add_argument("--stage", choices=("short", "long"), default="short"); capacity_parser.add_argument("--dry-run", action="store_true")
    capacity_parser.add_argument("--submit", action="store_true")
    eval_create = sub.add_parser("create-evaluation-experiment")
    eval_create.add_argument("evaluation_id"); eval_create.add_argument("--material", required=True); eval_create.add_argument("--name", required=True); eval_create.add_argument("--hypothesis", required=True); eval_create.add_argument("--protocol", default=BENCHMARK_PROTOCOL_ID)
    checkpoint = sub.add_parser("register-checkpoint")
    checkpoint.add_argument("--evaluation", required=True); checkpoint.add_argument("--material", required=True); checkpoint.add_argument("--run-id", required=True); checkpoint.add_argument("--checkpoint", default=""); checkpoint.add_argument("--set", dest="set_name", choices=("core", "exploratory"), default="core")
    eval_run = sub.add_parser("run-directional-benchmark")
    eval_run.add_argument("evaluation_id"); eval_run.add_argument("--set", dest="set_name", choices=("core", "exploratory", "all"), default="core"); eval_run.add_argument("--submit", action="store_true")
    eval_summary = sub.add_parser("summarize-evaluation")
    eval_summary.add_argument("evaluation_id")
    summary = sub.add_parser("summary"); summary.add_argument("--material", default=""); summary.add_argument("--experiment-type", default="")
    summary.add_argument("--stage", choices=("short", "long"), default="")
    summary.add_argument("--budget", type=float, default=None)
    args = parser.parse_args(argv); root = args.root or project_root()
    if args.command == "create-experiment":
        print(json.dumps(create_experiment(root, args.experiment_id, material=args.material, name=args.name, hypothesis=args.hypothesis, controlled=args.controlled, changed=args.changed, run_type_value=args.run_type, experiment_type=args.experiment_type, stage=args.stage), indent=2))
    elif args.command == "register-run":
        print(json.dumps(register_run(root, material=args.material, run_id=args.run_id, experiment_id=args.experiment, run_type_value=args.run_type), indent=2))
    elif args.command == "create-evaluation-experiment":
        print(json.dumps(create_evaluation_experiment(root, args.evaluation_id, material=args.material, name=args.name, hypothesis=args.hypothesis, protocol=args.protocol), indent=2))
    elif args.command == "register-checkpoint":
        print(json.dumps(register_checkpoint(root, evaluation_id=args.evaluation, material=args.material, run_id=args.run_id, checkpoint=args.checkpoint, set_name=args.set_name), indent=2))
    elif args.command == "run-directional-benchmark":
        print(json.dumps(run_evaluation_benchmark(root, args.evaluation_id, set_name=args.set_name, submit=args.submit), indent=2))
    elif args.command == "summarize-evaluation":
        print(json.dumps({"summary": [str(path) for path in summarize_evaluation(root, args.evaluation_id)]}, indent=2))
    elif args.command in {"basis-size-plan", "capacity-plan"}:
        if args.submit and args.stage != "short":
            parser.error("Stage 2 generates candidates only; --submit supports short runs")
        result = submit_basis_size_training(root, args.material, dry_run=args.dry_run) if args.submit else plan_basis_size_training(root, args.material, args.stage, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
    elif args.command == "benchmark-plan":
        records = [read_json(path) for path in sorted((store_root(root) / "runs").glob("*/*.json"))]
        if args.material:
            records = [record for record in records if record and record.get("material") == args.material]
        plans = prepare_benchmark_plans(root, [record for record in records if record])
        if args.submit:
            for graph in plans:
                submit_benchmark_graph(graph)
                write_json(Path(graph["nodes"][0]["script"]).with_name("job-graph.json"), graph)
        save_records(root, records)
        print(json.dumps({"plans": len(plans), "root": str(benchmark_store(root))}, indent=2))
        return 0
    else:
        records = update_job_status(root, args.material, plan_benchmarks=args.experiment_type != BASIS_SIZE_EXPERIMENT_TYPE) if args.command in {"update-job-status", "reconcile"} else [read_json(path) for path in sorted((store_root(root) / "runs").glob("*/*.json"))]
        destination = None
        if args.experiment_type:
            records = basis_size_report_records(records) if args.experiment_type == BASIS_SIZE_EXPERIMENT_TYPE else [record for record in records if record and record.get("experiment_type") == args.experiment_type]
        if args.material or args.experiment_type:
            destination = root / "results/summaries" / "scoped" / (args.experiment_type or "all") / (args.material or "all")
        if args.command == "summary":
            if args.material:
                records = [record for record in records if record and record.get("material") == args.material]
            if args.stage:
                records = [r for r in records if r.get("run_type") == args.stage]
            if args.budget is not None:
                records = [r for r in records if number(r.get("budget")) == args.budget]
            if args.stage or args.budget is not None:
                destination = (destination or root / "results/summaries/scoped/all/all") / (args.stage or "all") / str(args.budget or "all")
        paths = write_summary(root, [r for r in records if r], destination=destination)
        print(json.dumps({"records": len(records), "summary": [str(path) for path in paths]}, indent=2))
    return 0


# Older submitted scripts can still import these names through their forwarding module.
CAPACITY_EXPERIMENT_TYPE = BASIS_SIZE_EXPERIMENT_TYPE
reconcile = update_job_status
CAPACITY_HYPOTHESIS = BASIS_SIZE_HYPOTHESIS
CAPACITY_MANIFEST_RELATIVE = BASIS_SIZE_RUN_PLAN_RELATIVE
CAPACITY_GRID = BASIS_SIZE_GRID
ensure_capacity_experiment = ensure_basis_size_experiment
capacity_manifest_path = basis_size_run_plan_path
load_capacity_candidates = load_basis_size_candidates
capacity_reuse = basis_size_reuse
capacity_storage_preflight = check_storage
capacity_plan = plan_basis_size_training
attach_capacity_formal_results = attach_basis_size_results
capacity_report_records = basis_size_report_records
dispatch_capacity = submit_basis_size_training

if __name__ == "__main__":
    raise SystemExit(main())
