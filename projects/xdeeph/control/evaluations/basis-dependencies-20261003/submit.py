#!/usr/bin/env python3
"""Submit the missing dependencies of the current 24 basis positions once."""

import json
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path("/share/lws/projects/xdeeph")
sys.path.insert(0, str(ROOT / "code"))
from common.paths import checkpoint_binding, run_directory
from evaluation import register_long_supplement as registration
from evaluation import submit_basis_size_smoothness as smoothness
from evaluation.basis_size_metrics import formal_summary
from evaluation.smoothness.infer import preflight_profile
from run_management.experiment_manager import benchmark_script
from training import submit_basis_size_long_training as training

CONTROL = Path(__file__).resolve().parent
PYTHON = "/share/lws/environments/deeph/bin/python"
COMPLETION = "retrain-20261002-basis-gaussian-default128"
LONG_PARENTS = {
    ("CrI3", "gaussian-n96"): "15382",
    ("CrI3", "bessel-n12"): "15326",
    ("CrI3", "bessel-n20"): "15327",
    ("NiBr2", "bessel-n12"): "15328",
    ("NiBr2", "bessel-n16"): "15329",
    ("NiBr2", "bessel-n20"): "15330",
}
SHORT_PARENTS = {"CrI3": "15291", "NiBr2": "15293"}
SHORT_SCORING = {("NiBr2", "bessel-n12"): "15385", ("NiBr2", "bessel-n16"): "15387", ("NiBr2", "bessel-n20"): "15389"}


def job_info(job_id):
    result = subprocess.run(["scontrol", "show", "job", "-o", job_id], check=True, capture_output=True, text=True)
    text = result.stdout
    state = re.search(r"\bJobState=(\S+)", text)
    if not state or state[1] not in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "COMPLETED"}:
        raise RuntimeError(f"Unusable dependency {job_id}: {text}")
    return text


def save(report):
    smoothness.write_json(CONTROL / "submissions.json", report)


def inventory():
    queue = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j|%T|%Z|%E"], check=True, capture_output=True, text=True).stdout
    positions = []
    for material in ("CrI3", "NiBr2"):
        for suffix in ("gaussian-n96", "gaussian-default128", "gaussian-n160", "bessel-n12", "bessel-n16", "bessel-n20"):
            for stage in ("short", "long"):
                run_id = "capacity-scan-" + suffix + ("-long" if stage == "long" else "")
                if suffix == "gaussian-default128":
                    run_id = COMPLETION + ("-long" if stage == "long" else "")
                result = smoothness.evaluation_root(material, stage, run_id)
                complete = bool(formal_summary(result, run_id))
                parent = SHORT_PARENTS.get(material) if suffix == "gaussian-default128" and stage == "short" else LONG_PARENTS.get((material, suffix)) if stage == "long" else None
                scoring = SHORT_SCORING.get((material, suffix)) if stage == "short" else "15332" if material == "CrI3" and suffix == "bessel-n12" else None
                try:
                    binding = checkpoint_binding(material, run_id, ROOT)
                except (RuntimeError, FileNotFoundError):
                    binding = None
                positions.append({"material": material, "basis": suffix, "stage": stage, "run_id": run_id,
                                  "training_job": parent, "checkpoint": binding["model_path"] if binding else None,
                                  "smoothness_complete": complete, "smoothness_job": scoring})
    return {"positions": positions, "slurm_queue": queue}


def attach_smoothness(report, material, run_id, stage, basis_type, basis_num, parent):
    parent_text = job_info(parent)
    source = run_directory(material, run_id, ROOT) / "config.toml"
    config = tomllib.loads(source.read_text())
    advanced = config["model"]["advanced"]
    actual = (advanced.get("basis_type", "gaussian"), advanced.get("basis_num", 0))
    if actual != (basis_type, basis_num):
        raise RuntimeError(f"Unexpected basis configuration: {source}")
    if str(source.parent) not in parent_text:
        raise RuntimeError(f"Dependency does not train the target run: {parent}")
    registration.prepare_roots([(material, run_id, basis_type, basis_num)], stage)
    root = smoothness.evaluation_root(material, stage, run_id)
    if formal_summary(root, run_id):
        report["reused"].append({"material": material, "run_id": run_id, "kind": "completed_smoothness"})
        save(report)
        return
    directory = CONTROL / material / run_id
    directory.mkdir(parents=True, exist_ok=True)
    command = shlex.join([PYTHON, str(ROOT / "code/evaluation/register_long_supplement.py"),
                          "--material", material, "--run-id", run_id, "--stage", stage,
                          "--basis-type", basis_type, "--basis-num", str(basis_num)])
    text = benchmark_script(directory, material, run_id, "qdd10nb24a10g1", command)
    label = f"{'G' if basis_type == 'gaussian' else 'B'}{128 if basis_type == 'gaussian' and basis_num == 0 else basis_num}"
    text = re.sub(r"#SBATCH --job-name=.*", f"#SBATCH --job-name=basis-DTR-{material}-{label}-{stage}", text)
    text = text.replace("set -euo pipefail", "#SBATCH --time=02:00:00\nset -euo pipefail")
    script = directory / "submit.sh"
    if script.exists() and script.read_text() != text:
        raise RuntimeError(f"Existing script differs: {script}")
    if not script.exists():
        script.write_text(text)
    active = smoothness.active_job(directory)
    dependency = f"afterok:{parent}"
    job = smoothness.checked_submit(root, script, dependency)
    record = {"material": material, "run_id": run_id, "stage": stage, "job_id": job, "dependency": dependency,
              "kind": "smoothness", "script": str(script), "result_root": str(root)}
    report["reused" if active else "new_smoothness"].append(record)
    save(report)
    print(json.dumps(record), flush=True)


def main():
    report = {"scope": "Basis Size Comparison: 24 current positions", "new_training": [], "new_smoothness": [], "reused": [], "blockers": []}
    previous = smoothness.read_json(CONTROL / "submissions.json", {})
    if previous:
        report = previous
    snapshot = inventory()
    if not (CONTROL / "initial-state.json").exists():
        smoothness.write_json(CONTROL / "initial-state.json", snapshot)
    for job in [*SHORT_PARENTS.values(), *LONG_PARENTS.values(), *SHORT_SCORING.values(), "15332"]:
        job_info(job)
    for material in ("CrI3", "NiBr2"):
        for stage in ("short", "long"):
            manifest_path = ROOT / "results" / material / "evaluations-v3" / ("capacity-scan-20260929" + ("-long" if stage == "long" else "")) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for profile in ("zero", "perturbations"):
                preflight_profile(manifest, material, profile)
    for item in snapshot["positions"]:
        if item["smoothness_complete"]:
            report["reused"].append({**item, "kind": "completed_training_and_smoothness"})
        elif item["training_job"]:
            report["reused"].append({"material": item["material"], "run_id": item["run_id"], "kind": "training", "job_id": item["training_job"]})
        if item["smoothness_job"] and item["smoothness_job"] != "15332":
            report["reused"].append({"material": item["material"], "run_id": item["run_id"], "kind": "smoothness", "job_id": item["smoothness_job"], "dependency": None})
    save(report)
    # The existing registration job becomes the B12 chain entry, preserving its job ID.
    existing = job_info("15332")
    if "JobState=PENDING" not in existing:
        raise RuntimeError("15332 must still be pending before narrowing its scope")
    overrides = registration.read(registration.CONTROL / "dependency-targets.json", {})
    target = [["CrI3", "capacity-scan-bessel-n12-long", "bessel", 12]]
    if overrides.get("15332") != target:
        raise RuntimeError("Existing registration target override is missing")
    subprocess.run(["scontrol", "update", "JobId=15332", "Dependency=afterok:15326"], check=True)
    report["reused"].append({"material": "CrI3", "run_id": "capacity-scan-bessel-n12-long", "kind": "smoothness", "job_id": "15332",
                             "dependency": "afterok:15326", "previous_dependency": "afterok:15326:15327:15328:15329:15330"})
    save(report)
    for material, parent in SHORT_PARENTS.items():
        attach_smoothness(report, material, COMPLETION, "short", "gaussian", 0, parent)
        spec = training.Spec(material, COMPLETION, "gaussian", 0)
        dependency = f"afterok:{parent}"
        active = training.active_job(spec)
        training.prepare(spec, dependency)
        job = training.submit(spec, dependency)
        job = job.removeprefix("reused-active:")
        record = {"material": material, "run_id": spec.target_id, "kind": "training", "job_id": job, "dependency": dependency,
                  "source_run": COMPLETION, "config": str(spec.target / "config.toml"), "budget": training.BUDGET}
        report["reused" if active else "new_training"].append(record)
        save(report)
        print(json.dumps(record), flush=True)
        attach_smoothness(report, material, spec.target_id, "long", "gaussian", 0, job)
    for (material, suffix), parent in LONG_PARENTS.items():
        if parent == "15326":
            continue
        basis_type, n = suffix.split("-n")
        attach_smoothness(report, material, "capacity-scan-" + suffix + "-long", "long", basis_type, int(n), parent)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
