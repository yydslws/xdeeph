#!/usr/bin/env python3
"""LEGACY: isolated directional benchmark submitter.

New evaluations must use ``experiment_lifecycle.py run-directional-benchmark``.
This module remains only for reproducing historical phase-1 outputs and is not
called by the lifecycle benchmark workflow.

The script is deliberately conservative: it refuses to overwrite experiment
roots, records a runtime probe, performs ``sbatch --test-only`` for every
generated script, and skips any model with an existing active/completed run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib


PROJECT = Path("/share/lws/projects/xdeeph")
RESULTS = PROJECT / "results"
CODE = PROJECT / "code"
BENCHMARK_NAME = "directional-metric-benchmark-capacity-scan-20260930"
CAPACITY_MANIFEST = PROJECT / "experiments" / "capacity-scan-20260929" / "manifest.json"
REQUIRED_ENVIRONMENT = "DeepH-pack-v3"
V3_RUNTIME_ALIASES = (Path("/share/lws/environments/deeph"),)
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}
EXPECTED_LABELS = {
    "gaussian": {"n96": 96, "default128": 0, "n160": 160},
    "bessel": {"n12": 12, "n16": 16, "n20": 20},
}
LEGACY_SUPERSEDED = {
    "14603": "CrI3/basis-gaussian-n192",
    "14604": "NiBr2/basis-gaussian-n192",
    "14606": "NiBr2/basis-bessel-n288",
}


@dataclass(frozen=True)
class CapacityCandidate:
    material: str
    run_id: str
    family: str
    label: str
    basis_num: int
    run_path: Path

    @property
    def effective_basis_num(self) -> int:
        return 128 if self.family == "gaussian" and self.basis_num == 0 else self.basis_num

    @property
    def job_name(self) -> str:
        return f"dsm-{self.material}-{self.run_id}"


class CandidateUnavailable(RuntimeError):
    """A candidate is recorded but must not be submitted."""


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=check)


def load_capacity_candidates(material: str, manifest_path: Path = CAPACITY_MANIFEST) -> tuple[CapacityCandidate, ...]:
    """Load only the absolute-basis capacity grid from its source manifest."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"capacity manifest unavailable: {manifest_path}") from exc

    result: list[CapacityCandidate] = []
    for raw in manifest.get("candidates", []):
        if raw.get("material") != material:
            continue
        family = str(raw.get("family", ""))
        label = str(raw.get("label", ""))
        expected = EXPECTED_LABELS.get(family, {}).get(label)
        if expected is None or raw.get("basis_num") not in (None, expected):
            raise ValueError(f"invalid capacity candidate: {raw}")
        if re.search(r"(?:^|-)c(?:0p5|1|2|3|4|6)(?:-|$)", str(raw.get("run_id", ""))):
            raise ValueError(f"legacy basis alias is not a capacity candidate: {raw.get('run_id')}")
        run_id = str(raw.get("run_id", ""))
        if not run_id.startswith("capacity-scan-"):
            raise ValueError(f"capacity candidate has non-canonical run id: {run_id}")
        run_path = Path(raw.get("path") or PROJECT / "runs" / material / "runs-v3" / run_id)
        result.append(CapacityCandidate(material, run_id, family, label, int(expected), run_path))
    if not result:
        raise ValueError(f"no capacity candidates for {material} in {manifest_path}")
    return tuple(result)


def runtime_metadata(run_path: Path) -> dict[str, Any]:
    path = run_path / "runtime.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateUnavailable(f"missing or invalid runtime metadata: {path}") from exc
    environment = str(metadata.get("environment", ""))
    if REQUIRED_ENVIRONMENT not in environment:
        raise CandidateUnavailable(f"runtime is not {REQUIRED_ENVIRONMENT}: {environment or 'unknown'}")
    return metadata


def resolve_deeph(run_path: Path) -> Path:
    configured = os.environ.get("DEEPh_BIN")
    if configured:
        if "DeepH-pack-v2" in configured:
            raise CandidateUnavailable("DeepH-pack-v2 is not allowed for v3 checkpoints")
        candidates = [Path(configured)]
    else:
        metadata = runtime_metadata(run_path)
        environment = Path(str(metadata["environment"]))
        candidates = [environment / "bin" / "deeph"]
        candidates.extend(alias / "bin" / "deeph" for alias in V3_RUNTIME_ALIASES)
    for candidate in candidates:
        if "DeepH-pack-v2" in str(candidate):
            continue
        if not candidate.is_file():
            continue
        probe = run([str(candidate), "--help"], check=False)
        version = run([str(candidate), "--version"], check=False)
        if probe.returncode == 0 and version.returncode == 0 and "infer" in (probe.stdout + probe.stderr) and "1.3.2" in (version.stdout + version.stderr):
            return candidate
    raise CandidateUnavailable(f"no verified {REQUIRED_ENVIRONMENT} runtime for {run_path}")


def root(material: str, phase: str) -> Path:
    return RESULTS / material / BENCHMARK_NAME / phase


def source_cache(material: str) -> Path:
    graph_type = "HSwithM" if material == "NiBr2" else "HwithM"
    return RESULTS / material / "evaluations-v3" / "magnetic-smoothness" / "inputs" / "zero" / "graph" / f"{material}-magnetic-smoothness-zero.infer-{graph_type}.memory.npz"


def model_dir(candidate: CapacityCandidate) -> Path:
    candidates = sorted((candidate.run_path / "outputs").glob("*/model"), key=lambda path: path.stat().st_mtime_ns)
    for model in reversed(candidates):
        if (model / "train.toml").is_file() and (model / "variables.json").is_file() and (model / "params" / "best.pytree").exists() and (model / "states" / "best.pytree").exists():
            return model
    raise CandidateUnavailable(f"no valid checkpoint for {candidate.material}/{candidate.run_id}")


def _advanced(config: dict[str, Any]) -> dict[str, Any]:
    try:
        return config["model"]["advanced"]
    except KeyError as exc:
        raise CandidateUnavailable("missing [model.advanced] configuration") from exc


def _canonical_basis(family: str, value: int) -> int:
    return 128 if family == "gaussian" and value == 0 else value


def validate_candidate(candidate: CapacityCandidate) -> tuple[Path, dict[str, Any]]:
    """Verify that run config, model metadata, checkpoint and runtime agree."""
    if not candidate.run_path.is_dir():
        raise CandidateUnavailable(f"run directory missing: {candidate.run_path}")
    try:
        run_config = tomllib.loads((candidate.run_path / "config.toml").read_text(encoding="utf-8"))
        model = model_dir(candidate)
        model_config = tomllib.loads((model / "train.toml").read_text(encoding="utf-8"))
        variables = json.loads((model / "variables.json").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise CandidateUnavailable(f"invalid source configuration: {candidate.run_id}") from exc
    runtime = runtime_metadata(candidate.run_path)
    run_advanced = _advanced(run_config)
    model_advanced = _advanced(model_config)
    run_basis = int(run_advanced.get("basis_num", 0))
    model_basis = int(model_advanced.get("basis_num", variables.get("basis_num", -1)))
    run_family = run_advanced.get("basis_type", "gaussian" if candidate.family == "gaussian" else None)
    model_family = model_advanced.get("basis_type", "gaussian" if candidate.family == "gaussian" else None)
    if (run_family, _canonical_basis(candidate.family, run_basis)) != (candidate.family, candidate.effective_basis_num):
        raise CandidateUnavailable(f"run config basis mismatch: {candidate.run_id}")
    if (model_family, _canonical_basis(candidate.family, model_basis)) != (candidate.family, candidate.effective_basis_num):
        raise CandidateUnavailable(f"checkpoint basis mismatch: {candidate.run_id}")
    if variables.get("basis_type") != candidate.family or _canonical_basis(candidate.family, int(variables.get("basis_num", -1))) != candidate.effective_basis_num:
        raise CandidateUnavailable(f"checkpoint variables basis mismatch: {candidate.run_id}")
    for key in ("net_irreps", "num_blocks"):
        model_key = {"net_irreps": "irreps_fea", "num_blocks": "num_block"}[key]
        if run_advanced.get(key) != model_advanced.get(key) or run_advanced.get(key) != variables.get(model_key):
            raise CandidateUnavailable(f"model metadata mismatch ({key}): {candidate.run_id}")
    return model, {"runtime_id": runtime.get("runtime_id"), "environment": runtime.get("environment"), "model_dir": str(model)}


def write_config(path: Path, material: str, phase_root: Path, run_id: str, checkpoint: Path, deeph: Path) -> None:
    graph_type = "HSwithM" if material == "NiBr2" else "HwithM"
    text = f'''[system]\nnote = "directional metric benchmark {material} {run_id}"\ndevice = "gpu*1"\nfloat_type = "fp32"\nrandom_seed = 42\nlog_level = "info"\njax_memory_preallocate_percent = 75\n\n[data]\ninputs_dir = "{phase_root / 'inputs'}"\noutputs_dir = "{phase_root / 'jobs' / run_id / 'outputs'}"\n\n[data.dft]\ndata_dir_depth = 0\nvalidation_check = false\n\n[data.graph]\ndataset_name = "{material}-directional-benchmark"\ngraph_type = "{graph_type}"\nstorage_type = "memory"\ndisk_shards_num = 1\ndisk_shards_indices = []\ndisk_mem_buffer_size = 2048\nparallel_num = -1\nonly_save_graph = false\n\n[data.dataloader]\nsampler_type = "by_structure"\nbatch_size = 1\nmulti_way_jit_num = 1\nedge_budget = 8192\nbudget_structure_num = 1024\nasync_loading = false\nnum_workers = 0\nbuffer_size = 0\n\n[model]\nmodel_dir = "{checkpoint}"\nload_model_type = "best"\nload_model_epoch = -1\ndiffusion_iterations = 2\n\n[process.infer]\nstrategy = "standard"\noutput_into = "to_output"\nstandardize_gauge = false\ntarget_symmetrize = true\nvr_grid_energy_cutoff = -1.0\n'''
    path.write_text(text, encoding="utf-8")


def write_sbatch(path: Path, material: str, phase_root: Path, run_id: str, deeph: Path) -> None:
    log_root = Path("/share/lws/slurm")
    command = shlex.join([str(deeph), "infer", str(phase_root / "jobs" / run_id / "infer.toml")])
    text = f'''#!/bin/bash\n#SBATCH --job-name=dsm-{material}-{run_id}\n#SBATCH --partition=gpu\n#SBATCH --nodelist=qdd10nb24a10g1\n#SBATCH --gres=gpu:1\n#SBATCH --time=04:00:00\n#SBATCH --chdir={phase_root}\n#SBATCH --output={log_root}/dsm-{material}-{run_id}-%j.out\n#SBATCH --error={log_root}/dsm-{material}-{run_id}-%j.err\nset -euo pipefail\nmkdir -p "{phase_root / 'jobs' / run_id / 'outputs'}"\n{command}\n'''
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def active_job(material: str, run_id: str) -> str | None:
    result = run(["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T"], check=False)
    for line in result.stdout.splitlines():
        fields = line.split("|", 2)
        if len(fields) != 3:
            continue
        job_id, job_name, state = fields
        if job_name == f"dsm-{material}-{run_id}" and state in ACTIVE_STATES:
            return job_id
    return None


def inference_state(job_root: Path) -> str | None:
    for path in sorted(job_root.glob("outputs/*/deepx.log"), key=lambda item: item.stat().st_mtime_ns, reverse=True):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "[done] Inference completed!" in text:
            return "completed"
    return None


def legacy_status() -> dict[str, dict[str, str]]:
    return {
        job_id: {
            "run_id": run_id,
            "status": "superseded",
            "reason": "legacy source mismatch; not part of current capacity grid",
        }
        for job_id, run_id in LEGACY_SUPERSEDED.items()
    }


def prepare(material: str, phase: str, models: list[str]) -> Path:
    candidates = {candidate.run_id: candidate for candidate in load_capacity_candidates(material)}
    unknown = sorted(set(models) - set(candidates))
    if unknown:
        raise ValueError(f"models are not current capacity candidates: {unknown}")
    first_candidate = next(iter(candidates.values()))
    first_runtime = runtime_metadata(first_candidate.run_path)
    phase_root = root(material, phase)
    phase_root.mkdir(parents=True, exist_ok=True)
    manifest_path = phase_root / "benchmark_manifest.json"
    deeph: Path | None = None
    try:
        deeph = resolve_deeph(first_candidate.run_path)
    except CandidateUnavailable:
        # Keep candidate discovery useful when the recorded training runtime is
        # temporarily unavailable; no inference job is generated in this case.
        pass
    if not manifest_path.exists() and deeph is not None:
        generated_metadata = {"runtime.json", "legacy-status.json", "candidate-status.json"}
        for path in phase_root.iterdir():
            if path.name in generated_metadata and path.is_file():
                path.unlink()
        python_exe = deeph.parent / "python"
        command = [str(python_exe), str(CODE / "directional_benchmark_inputs.py"), material, "--source-cache", str(source_cache(material)), "--output", str(phase_root)]
        result = run(command)
        (phase_root / "prepare.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    runtime_info = {
        "deeph": str(deeph) if deeph else None,
        "runtime": first_runtime,
        "models": models,
        "phase": phase,
        "material": material,
        "source_manifest": str(CAPACITY_MANIFEST),
        "legacy_jobs": legacy_status(),
    }
    (phase_root / "runtime.json").write_text(json.dumps(runtime_info, indent=2) + "\n", encoding="utf-8")
    (phase_root / "legacy-status.json").write_text(json.dumps(legacy_status(), indent=2) + "\n", encoding="utf-8")
    statuses: dict[str, dict[str, Any]] = {}
    for run_id in models:
        candidate = candidates[run_id]
        job_root = phase_root / "jobs" / run_id
        try:
            checkpoint, metadata = validate_candidate(candidate)
            candidate_deeph = resolve_deeph(candidate.run_path)
        except CandidateUnavailable as exc:
            statuses[run_id] = {"state": "unavailable", "reason": str(exc), "source_run": str(candidate.run_path)}
            continue
        metadata["deeph"] = str(candidate_deeph)
        if inference_state(job_root):
            statuses[run_id] = {"state": "completed", **metadata}
            continue
        active = active_job(material, run_id)
        if active:
            statuses[run_id] = {"state": "active", "job_id": active, **metadata}
            continue
        job_root.mkdir(parents=True, exist_ok=True)
        expected_config = job_root / "infer.toml"
        expected_script = job_root / "infer.sbatch"
        if expected_config.exists() or expected_script.exists():
            if not expected_config.exists() or not expected_script.exists():
                raise RuntimeError(f"incomplete existing benchmark job: {job_root}")
            statuses[run_id] = {"state": "prepared", **metadata}
            continue
        write_config(expected_config, material, phase_root, run_id, checkpoint, candidate_deeph)
        write_sbatch(expected_script, material, phase_root, run_id, candidate_deeph)
        test = run(["sbatch", "--test-only", str(expected_script)], check=False)
        (job_root / "sbatch-test.log").write_text(test.stdout + test.stderr, encoding="utf-8")
        if test.returncode:
            raise RuntimeError(f"sbatch --test-only failed for {material}/{run_id}: {test.stdout}{test.stderr}")
        statuses[run_id] = {"state": "prepared", **metadata}
    (phase_root / "candidate-status.json").write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")
    return phase_root


def submit(material: str, phase: str, models: list[str]) -> None:
    phase_root = prepare(material, phase, models)
    jobs: dict[str, object] = {}
    statuses = json.loads((phase_root / "candidate-status.json").read_text(encoding="utf-8"))
    for run_id in models:
        script = phase_root / "jobs" / run_id / "infer.sbatch"
        state = inference_state(phase_root / "jobs" / run_id)
        status = statuses.get(run_id, {})
        if status.get("state") == "unavailable" and not script.exists():
            jobs[run_id] = status
            continue
        if state == "completed":
            jobs[run_id] = {"state": "completed"}
            continue
        if not script.exists():
            jobs[run_id] = status or {"state": "unavailable"}
            continue
        active = active_job(material, run_id)
        if active:
            jobs[run_id] = {"state": "active", "job_id": active}
            continue
        result = run(["sbatch", "--parsable", str(script)])
        jobs[run_id] = {"state": "submitted", "job_id": result.stdout.strip().split(";", 1)[0]}
    (phase_root / "submission.json").write_text(json.dumps({"material": material, "phase": phase, "jobs": jobs}, indent=2) + "\n", encoding="utf-8")
    status_path = phase_root / "state_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    status.update({"status": "submitted", "jobs": jobs})
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(jobs, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit", "candidates"))
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("--phase", default="capacity-scan")
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()
    if args.command == "candidates":
        rows = []
        for candidate in load_capacity_candidates(args.material):
            row = {
                "material": candidate.material,
                "run_id": candidate.run_id,
                "family": candidate.family,
                "label": candidate.label,
                "basis_num": candidate.basis_num,
                "effective_basis_num": candidate.effective_basis_num,
                "run_path": str(candidate.run_path),
            }
            try:
                model, metadata = validate_candidate(candidate)
            except CandidateUnavailable as exc:
                row.update({"state": "unavailable", "reason": str(exc)})
            else:
                row.update({"state": "available", "model_dir": str(model), **metadata})
            rows.append(row)
        print(json.dumps(rows, indent=2))
        return
    models = args.models or [candidate.run_id for candidate in load_capacity_candidates(args.material)]
    if args.command == "prepare":
        print(prepare(args.material, args.phase, models))
    else:
        submit(args.material, args.phase, models)


if __name__ == "__main__":
    main()
