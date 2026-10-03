#!/usr/bin/env python3
"""Submit basis size runs to the existing formal smoothness evaluation."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import importlib.util
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

from evaluation.basis_size_metrics import formal_summary
from run_management.experiment_manager import (
    BASIS_SIZE_EXPERIMENT_TYPE,
    benchmark_script,
    check_storage,
    read_json,
    update_job_status,
    valid_checkpoint,
    save_records,
    ensure_basis_size_experiment,
    experiment_path,
    write_json,
)

from common.paths import project_root, run_directory, checkpoint_binding

ROOT = project_root()
PYTHON = Path("/share/lws/environments/deeph/bin/python")
DEEPh = Path("/share/lws/environments/deeph/bin/deeph")
TOOLS = ROOT / "code/evaluation/smoothness"


def evaluation_root(material: str, stage: str, run_id: str | None = None) -> Path:
    if run_id:
        return ROOT / "results" / material / "se-taylor-v1" / run_id
    return ROOT / "control/evaluations/capacity-scan" / material / stage


def historical_input_root(material: str, stage: str) -> Path:
    suffix = "-long" if stage == "long" else ""
    return (
        ROOT
        / "results"
        / material
        / "evaluations-v3"
        / f"capacity-scan-20260929{suffix}"
    )


def ensure_long_inputs(root: Path, short_root: Path) -> None:
    for profile in ("zero", "perturbations"):
        source = short_root / "inputs" / profile / "graph"
        if not source.is_dir():
            raise FileNotFoundError(f"Missing formal evaluation graph inputs: {source}")
        destination = root / "inputs" / profile / "graph"
        if destination.is_symlink() or destination.exists():
            if destination.resolve() != source.resolve():
                raise RuntimeError(f"Long evaluation graph differs from short protocol: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)


def isolated_cache_config(
    text: str, directory: Path, manifest: dict, profile: str, generation: int
) -> dict:
    """Keep identical graph data while isolating DeepH's input-local JIT cache."""
    graph = Path(manifest["profiles"][profile]["graph_path"])
    if not graph.is_file():
        raise FileNotFoundError(f"Missing formal evaluation graph: {graph}")
    inputs = directory / f"inputs-jit-{generation}"
    inputs.mkdir(parents=True, exist_ok=True)
    link = inputs / "graph"
    if link.is_symlink() or link.exists():
        if link.resolve() != graph.parent.resolve():
            raise RuntimeError(f"Isolated graph differs from formal protocol: {link}")
    else:
        link.symlink_to(graph.parent, target_is_directory=True)
    config = tomllib.loads(text)
    config["data"]["inputs_dir"] = str(inputs)
    return config


def storage_guard(root: Path) -> None:
    preflight = check_storage(ROOT)
    write_json(root / "capacity-preflight.json", preflight)
    if not preflight["submit_allowed"]:
        raise RuntimeError(
            "Formal basis size evaluation paused: storage checks failed"
        )


def active_job(directory: Path) -> str | None:
    output = subprocess.run(
        ["squeue", "-u", "lws", "-h", "-o", "%i|%T|%Z"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    for line in output.splitlines():
        parts = line.split("|", 2)
        if (
            len(parts) == 3
            and parts[1] in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING"}
            and Path(parts[2]).resolve() == directory.resolve()
        ):
            return parts[0]
    return None


def checked_submit(root: Path, script: Path, dependency: str | None = None) -> str:
    existing = active_job(script.parent)
    if existing:
        return existing
    storage_guard(root)
    text = script.read_text(encoding="utf-8")
    for required in (
        "--partition=gpu",
        "--nodelist=qdd10nb24a10g1",
        "--gres=gpu:1",
        "--output=/share/lws/slurm/%x-%j.out",
        "--error=/share/lws/slurm/%x-%j.err",
    ):
        if required not in text:
            raise RuntimeError(f"Slurm preflight missing {required}: {script}")
    if "/home/lws" in text:
        raise RuntimeError(f"Slurm preflight found /home/lws: {script}")
    subprocess.run(
        ["sbatch", "--test-only", str(script)],
        check=True,
        capture_output=True,
        text=True,
    )
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency={dependency}")
    command.append(str(script))
    result = (
        subprocess.run(command, check=True, capture_output=True, text=True)
        .stdout.strip()
        .split(";", 1)[0]
    )
    if not result.isdigit():
        raise RuntimeError(f"Unexpected sbatch output: {result}")
    write_json(
        script.with_suffix(".submission.json"),
        {"job_id": result, "script": str(script)},
    )
    return result


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(
        f"capacity_existing_{name}", TOOLS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def controller_script(
    root: Path, material: str, run_id: str, stage: str, phase: str
) -> Path:
    directory = root / "capacity-controllers" / run_id / phase
    directory.mkdir(parents=True, exist_ok=True)
    command = shlex.join(
        [
            str(PYTHON),
            str(ROOT / "code/evaluation/submit_basis_size_smoothness.py"),
            "controller",
            "--material",
            material,
            "--stage",
            stage,
            "--run-id",
            run_id,
            "--phase",
            phase,
        ]
    )
    script = directory / "submit.sh"
    text = benchmark_script(directory, material, run_id, "qdd10nb24a10g1", command)
    # Keep names short enough for the site's Slurm job-name limit.
    name = f"cap-{material}-{run_id.removeprefix('capacity-scan-')}-{phase[:4]}"
    text = (
        "\n".join(
            f"#SBATCH --job-name={name}"
            if line.startswith("#SBATCH --job-name=")
            else line
            for line in text.splitlines()
        )
        + "\n"
    )
    script.write_text(text, encoding="utf-8")
    return script


def configured_controller(root: Path, material: str, stage: str):
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    # Run management applies the MAE filter; the scorer keeps its recorded formula.
    os.environ.update(
        {
            "XDEEPH_DATA_ROOT": str(ROOT / "runs"),
            "XDEEPH_RESULTS_ROOT": str(ROOT / "runs"),
            "SMOOTHNESS_EVALUATION_ROOT": str(root),
            "SMOOTHNESS_SKIP_INDEX_REFRESH": "1",
            "SMOOTHNESS_SKIP_ACCURACY_GATE": "1",
        }
    )
    control = load_tool("share_smoothness")

    def submit_controller(result_root, mat, run_id, phase, dependency=None):
        script = controller_script(result_root, mat, run_id, stage, phase)
        return checked_submit(result_root, script, dependency)

    def infer_submit(result_root, mat, run_id, profile, long, structure_id=None):
        storage_guard(result_root)
        infer = load_tool("infer")
        manifest = read_json(result_root / "manifest.json")
        infer.preflight_profile(manifest, mat, profile)
        if structure_id is not None:
            import re
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(structure_id))
            directory = result_root / "jobs" / run_id / profile / f"structure-{slug}"
        else:
            directory = result_root / "jobs" / run_id / profile
        existing = active_job(directory)
        if existing:
            return existing
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "outputs").mkdir(exist_ok=True)
        model = infer.latest_model(mat, run_id)
        output = result_root / "jobs" / run_id / profile / "outputs"
        output.mkdir(parents=True, exist_ok=True)
        expected = infer.config_text(mat, run_id, profile, output, model)
        structure_manifest = None
        if structure_id is not None:
            selected = infer.structure_records(manifest, profile, structure_id)
            source_graph = infer.profile_graph_path(manifest, profile)
            graph = directory / "inputs" / "graph" / source_graph.name
            if not graph.exists():
                infer.slice_graph_cache(source_graph, graph, [index for index, _ in selected],
                                        [str(row["state_id"]) for _, row in selected])
            structure_manifest = infer.structure_manifest(manifest, profile, structure_id, graph)
            expected = infer.config_text(mat, run_id, profile, output, model,
                                         inputs_dir=graph.parent.parent,
                                         dataset=manifest["profiles"][profile]["dataset_name"])
        config = directory / "config.toml"
        options = read_json(result_root / "jobs" / run_id / "runtime-options.json", {})
        generation = options.get("jit_cache_generation")
        if generation:
            import tomli_w

            expected = tomli_w.dumps(
                isolated_cache_config(expected, directory, structure_manifest or manifest, profile, generation)
            )
            config = directory / f"config-jit-{generation}.toml"
        if config.exists() and config.read_text(encoding="utf-8") != expected:
            raise RuntimeError(f"Existing infer configuration differs: {config}")
        config.write_text(expected, encoding="utf-8")
        infer_arguments = (
            [str(PYTHON), str(ROOT / "code/evaluation/basis_size_infer.py"), str(config)]
            if generation
            else [str(DEEPh), "infer", str(config)]
        )
        infer_command = shlex.join(infer_arguments)
        command = f"if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi\n{infer_command}"
        script = directory / "submit.sh"
        text = benchmark_script(directory, mat, run_id, "qdd10nb24a10g1", command)
        name = f"cap-{mat}-{run_id.removeprefix('capacity-scan-')}-{profile[:4]}"
        script.write_text(
            "\n".join(
                f"#SBATCH --job-name={name}"
                if line.startswith("#SBATCH --job-name=")
                else line
                for line in text.splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [str(DEEPh), "infer", "--dry-run", str(config)],
            check=True,
            capture_output=True,
            text=True,
        )
        return checked_submit(result_root, script)

    control.submit_controller = submit_controller
    control.infer_submit = infer_submit
    control.report = lambda result_root: update_job_status(
        ROOT, material, plan_benchmarks=False
    )
    return control


def plan(material: str, stage: str) -> dict:
    root = evaluation_root(material, stage)
    source = historical_input_root(material, "short") / "manifest.json"
    if not (root / "manifest.json").exists():
        manifest = read_json(source)
        if not manifest:
            raise RuntimeError(f"Formal evaluation inputs are missing: {source}")
        write_json(root / "manifest.json", manifest)
    if stage == "long":
        ensure_long_inputs(root, source.parent)
    records = update_job_status(ROOT, material, plan_benchmarks=False)
    selected = [
        record
        for record in records
        if record.get("experiment_type") == BASIS_SIZE_EXPERIMENT_TYPE
        and record.get("current_capacity_candidate")
        and record["run_type"] == stage
    ]
    preflight = check_storage(ROOT)
    candidates = []
    for record in selected:
        try:
            retained = checkpoint_binding(material, record["run_id"], ROOT)
        except (FileNotFoundError, RuntimeError):
            retained = None
        eligible = (
            record["training"]["status"] == "completed"
            and retained is not None
        )
        candidate_root = evaluation_root(material, stage, record["run_id"])
        candidate_root.mkdir(parents=True, exist_ok=True)
        if not (candidate_root / "manifest.json").exists():
            (candidate_root / "manifest.json").write_bytes((root / "manifest.json").read_bytes())
        complete = bool(formal_summary(candidate_root, record["run_id"]))
        script = (
            controller_script(candidate_root, material, record["run_id"], stage, "start")
            if eligible and not complete
            else None
        )
        candidates.append(
            {
                "run_id": record["run_id"],
                "result_root": str(candidate_root),
                "eligible": eligible,
                "status": "completed"
                if complete
                else "planned"
                if eligible
                else "ineligible",
                "script": str(script) if script else "",
            }
        )
    result = {
        "material": material,
        "stage": stage,
        "root": str(root),
        "preflight": preflight,
        "candidates": candidates,
    }
    write_json(root / "capacity-evaluation-plan.json", result)
    for record in selected:
        record["evaluation"]["submission_preflight"] = preflight
        record["evaluation"]["capacity_plan_path"] = str(
            root / "capacity-evaluation-plan.json"
        )
    save_records(ROOT, selected)
    experiment = ensure_basis_size_experiment(ROOT, material)
    experiment["submission_preflight"] = preflight
    experiment.setdefault("formal_evaluation_plans", {})[stage] = str(
        root / "capacity-evaluation-plan.json"
    )
    write_json(ROOT / "control/status-sync/experiments" / experiment["experiment_id"] / "evaluation-plans.json",
               {"submission_preflight": preflight, "formal_evaluation_plans": experiment["formal_evaluation_plans"]})
    return result


def test_plan(result: dict) -> dict:
    checks = []
    for item in result["candidates"]:
        if not item["script"]:
            continue
        response = subprocess.run(
            ["sbatch", "--test-only", item["script"]],
            text=True,
            capture_output=True,
            check=False,
        )
        checks.append(
            {
                "run_id": item["run_id"],
                "script": item["script"],
                "returncode": response.returncode,
                "stdout": response.stdout,
                "stderr": response.stderr,
            }
        )
    result["slurm_preflight"] = {
        "passed": all(check["returncode"] == 0 for check in checks),
        "checks": checks,
    }
    write_json(Path(result["root"]) / "capacity-evaluation-plan.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("plan", "submit", "controller"), nargs="?", default="plan"
    )
    parser.add_argument("--material", choices=("CrI3", "NiBr2"), required=True)
    parser.add_argument("--stage", choices=("short", "long"), default="short")
    parser.add_argument("--run-id")
    parser.add_argument("--fresh-jit-cache", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--phase", choices=("start", "zero", "score", "stream-zero", "stream-perturb"), default="start")
    args = parser.parse_args()
    if args.fresh_jit_cache and (args.command != "submit" or not args.run_id):
        parser.error("--fresh-jit-cache requires submit and --run-id")
    root = evaluation_root(args.material, args.stage)
    if args.command == "controller":
        root = evaluation_root(args.material, args.stage, args.run_id)
        storage_guard(root)
        control = configured_controller(root, args.material, args.stage)
        control.controller(root, args.material, args.run_id, args.phase)
        if args.phase == "score":
            from analysis.build_basis_size_summary import sync

            diagnostic = (
                ROOT
                / "results"
                / args.material
                / "directional-metric-benchmark-capacity-scan-20260930/capacity-scan"
            )
            sync(diagnostic, args.material, ROOT / "control")
        return
    result = plan(args.material, args.stage)
    if args.test_only:
        if args.command != "plan":
            parser.error("--test-only supports plan only")
        result = test_plan(result)
    if args.command == "submit":
        if args.run_id and args.run_id not in {item["run_id"] for item in result["candidates"]}:
            parser.error("--run-id is not a candidate in this material/stage")
        storage_guard(root)
        control = configured_controller(root, args.material, args.stage)
        scope = {
            "material": args.material,
            "run_ids": [item["run_id"] for item in result["candidates"]],
            "category": "basis_capacity_scan",
            "snr_gate": False,
            "long": args.stage == "long",
        }
        previous = read_json(root / "expected-models.json", {})
        if previous and any(
            previous.get(key) != scope[key]
            for key in ("material", "category", "snr_gate", "long")
        ):
            raise RuntimeError(f"Existing formal controller scope differs: {root}")
        scope["run_ids"] = sorted(
            set(scope["run_ids"]) | set(previous.get("run_ids", []))
        )
        write_json(root / "expected-models.json", scope)
        for item in result["candidates"]:
            if args.run_id and item["run_id"] != args.run_id:
                continue
            if not item["eligible"] or item["status"] == "completed":
                continue
            root = Path(item["result_root"])
            write_json(root / "expected-models.json", {**scope, "run_ids": [item["run_id"]]})
            control = configured_controller(root, args.material, args.stage)
            active = next(
                (
                    job
                    for phase in ("start", "zero", "score")
                    if (
                        job := active_job(
                            root / "capacity-controllers" / item["run_id"] / phase
                        )
                    )
                ),
                None,
            )
            if not active:
                active = next(
                    (
                        job
                        for profile in ("zero", "perturbations")
                        if (job := active_job(root / "jobs" / item["run_id"] / profile))
                    ),
                    None,
                )
            if active:
                item.update({"job_id": active, "status": "existing_active"})
                continue
            if args.fresh_jit_cache:
                options_path = root / "jobs" / item["run_id"] / "runtime-options.json"
                options = read_json(options_path, {})
                options["jit_cache_generation"] = options.get("jit_cache_generation", 0) + 1
                write_json(options_path, options)
                item["runtime_options_path"] = str(options_path)
            phase = (
                "score"
                if control.complete_outputs(root, item["run_id"], "perturbations")
                else "zero"
                if control.complete_outputs(root, item["run_id"], "zero")
                else "start"
            )
            item["job_id"] = control.submit_controller(
                root, args.material, item["run_id"], phase
            )
            item.update({"status": "existing_active", "submitted_phase": phase})
            write_json(root / "capacity-evaluation-plan.json", result)
        write_json(root / "capacity-evaluation-plan.json", result)
    import json

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
