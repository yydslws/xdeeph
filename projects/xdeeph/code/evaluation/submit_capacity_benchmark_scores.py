#!/usr/bin/env python3
"""Submit idempotent scoring and report jobs for completed capacity-scan inference."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import json
import subprocess
from pathlib import Path


PROJECT = Path("/share/lws/projects/xdeeph")
RESULTS = PROJECT / "results"
CODE = PROJECT / "code"
PYTHON = "/share/lws/environments/deeph/bin/python"
BENCHMARK = "directional-metric-benchmark-capacity-scan-20260930"
MODELS = {
    "CrI3": ("capacity-scan-gaussian-n96", "capacity-scan-gaussian-default128", "capacity-scan-gaussian-n160", "capacity-scan-bessel-n12", "capacity-scan-bessel-n16", "capacity-scan-bessel-n20"),
    "NiBr2": ("capacity-scan-gaussian-n96", "capacity-scan-gaussian-n160", "capacity-scan-bessel-n12", "capacity-scan-bessel-n16", "capacity-scan-bessel-n20"),
}
ALL_MODELS = {
    "CrI3": MODELS["CrI3"],
    "NiBr2": ("capacity-scan-gaussian-n96", "capacity-scan-gaussian-default128", "capacity-scan-gaussian-n160", "capacity-scan-bessel-n12", "capacity-scan-bessel-n16", "capacity-scan-bessel-n20"),
}


def root(material: str) -> Path:
    return RESULTS / material / BENCHMARK / "capacity-scan"


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=check)


def ready_models(material: str) -> tuple[list[str], list[str]]:
    benchmark_root = root(material)
    manifest_path = benchmark_root / "benchmark_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {str(row["state_id"]) for row in manifest["records"]}
    ready: list[str] = []
    unavailable: list[str] = []
    for model in ALL_MODELS[material]:
        model_root = benchmark_root / "jobs" / model
        outputs = {path.parent.name for path in model_root.rglob("hamiltonian_pred.h5")}
        if expected.issubset(outputs):
            ready.append(model)
        else:
            unavailable.append(model)
    return ready, unavailable


def job_script(path: Path, *, material: str, model: str | None = None, dependency: str = "") -> str:
    benchmark_root = root(material)
    if model:
        name = f"dsm-score-{material}-{model.removeprefix('capacity-scan-')}"
        command = f"{PYTHON} {CODE / 'evaluation/directional_benchmark_score.py'} --root '{benchmark_root}' --model-id '{model}'"
    else:
        name = f"dsm-report-{material}"
        command = " && ".join((
            f"{PYTHON} {CODE / 'analysis/directional_benchmark_report.py'} --root '{benchmark_root}'",
            f"{PYTHON} {CODE / 'analysis/sync_capacity_benchmark.py'} --root '{benchmark_root}' --material '{material}'",
        ))
    dependency_line = f"#SBATCH --dependency=afterok:{dependency}" if dependency else ""
    return "\n".join((
        "#!/bin/bash",
        f"#SBATCH --job-name={name}",
        "#SBATCH --partition=gpu",
        "#SBATCH --nodelist=qdd10nb24a10g1",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --time=04:00:00",
        f"#SBATCH --chdir={benchmark_root}",
        "#SBATCH --output=/share/lws/slurm/%x-%j.out",
        "#SBATCH --error=/share/lws/slurm/%x-%j.err",
        dependency_line,
        "set -euo pipefail",
        command,
        "",
    ))


def active_job(job_name: str) -> str | None:
    result = run(["squeue", "-h", "-u", "lws", "-n", job_name, "-o", "%A"], check=False)
    ids = [line.strip() for line in result.stdout.splitlines() if line.strip().isdigit()]
    return ids[0] if ids else None


def submit_script(path: Path, *, dependency: str = "") -> str:
    result = run(["sbatch", "--test-only", str(path)])
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterok:{dependency}")
    command.append(str(path))
    response = run(command).stdout.strip().split(";", 1)[0]
    if not response.isdigit():
        raise RuntimeError(f"unexpected sbatch response: {response!r}")
    return response


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=tuple(MODELS), action="append")
    parser.add_argument("--submit", action="store_true", help="run sbatch after --test-only")
    args = parser.parse_args()
    materials = args.material or list(MODELS)
    for material in materials:
        benchmark_root = root(material)
        jobs_root = benchmark_root / "score-jobs"
        jobs_root.mkdir(parents=True, exist_ok=True)
        ready, unavailable = ready_models(material)
        status_path = benchmark_root / "score_submission.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"material": material, "jobs": {}}
        status["protocol"] = "directional-response-benchmark-v2"
        status["ready_models"] = ready
        status["unavailable_models"] = unavailable
        score_ids: list[str] = []
        for model in ready:
            model_status = benchmark_root / "models" / model / "status.json"
            if model_status.is_file() and json.loads(model_status.read_text(encoding="utf-8")).get("status") == "scored":
                status["jobs"].setdefault(model, {})["state"] = "completed"
                continue
            name = f"dsm-score-{material}-{model.removeprefix('capacity-scan-')}"
            script = jobs_root / f"score-{model}.sh"
            expected = job_script(script, material=material, model=model)
            if not script.exists() or script.read_text(encoding="utf-8") != expected:
                script.write_text(expected, encoding="utf-8")
                script.chmod(0o755)
            existing = active_job(name)
            if existing:
                job_id = existing
                state = "active"
            elif args.submit:
                job_id = submit_script(script)
                state = "submitted"
            else:
                job_id = ""
                state = "planned"
            status["jobs"][model] = {"state": state, "job_id": job_id, "script": str(script)}
            if job_id:
                score_ids.append(job_id)
        report_name = f"dsm-report-{material}"
        report_script = jobs_root / "report.sh"
        expected_report = job_script(report_script, material=material, dependency=":".join(score_ids))
        if not report_script.exists() or report_script.read_text(encoding="utf-8") != expected_report:
            report_script.write_text(expected_report, encoding="utf-8")
            report_script.chmod(0o755)
        report_path = benchmark_root / "Smoothness_Metric_Benchmark_Report.md"
        report_job = active_job(report_name)
        if report_path.is_file() and all((benchmark_root / "models" / model / "status.json").is_file() for model in ready):
            status["report"] = {"state": "completed", "script": str(report_script)}
        elif report_job:
            status["report"] = {"state": "active", "job_id": report_job, "script": str(report_script)}
        elif args.submit:
            job_id = submit_script(report_script, dependency=":".join(score_ids)) if score_ids else submit_script(report_script)
            status["report"] = {"state": "submitted", "job_id": job_id, "script": str(report_script)}
        else:
            status["report"] = {"state": "planned", "script": str(report_script)}
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"material": material, "ready": ready, "unavailable": unavailable, "report": status["report"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
