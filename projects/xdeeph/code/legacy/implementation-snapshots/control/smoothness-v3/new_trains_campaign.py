#!/share/lws/environments/deeph/bin/python
"""Schedule isolated smoothness checks for the 2026-09-28 training campaign."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/share/lws/projects/xdeeph")
LEGACY = PROJECT / "legacy"
TOOLS = PROJECT / "code" / "control" / "smoothness-v3"
PYTHON = Path("/share/lws/environments/deeph/bin/python")
CAMPAIGNS = {
    "CrI3": "magnetic-smoothness-20260928-new-trains",
    "NiBr2": "magnetic-smoothness-20260929-tangent-5-10-20",
}
NIBR2_TANGENT_ANGLES = (5.0, 10.0, 20.0)
NIBR2_PILOT_MODEL = "wide-lr-2p5e-4-long"
NIBR2_SPLIT_PATH = (
    PROJECT / "runs" / "NiBr2" / "runs-v3" / "wide-lr-2p5e-4-long"
    / "outputs" / "2026-09-27_23-16-20" / "dataset_split.json"
)
NIBR2_SOURCE_CACHE = Path("/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz")
SCORE_STAGES = frozenset({"zero-score", "final-score"})
SCORE_NODE = "qdd10nb24a10g1"
SCORE_MEMORY = "15500M"


def root(material: str) -> Path:
    return PROJECT / "results" / material / "evaluations-v3" / CAMPAIGNS[material]


def environment(material: str) -> dict[str, str]:
    result = os.environ.copy()
    result.update({
        "SMOOTHNESS_EVALUATION_ROOT": str(root(material)),
        "XDEEPH_TOOLS_ROOT": str(TOOLS),
        "MPLCONFIGDIR": str(PROJECT / "tmp" / "matplotlib"),
        "SMOOTHNESS_SKIP_ACCURACY_GATE": "1",
        "SMOOTHNESS_SKIP_INDEX_REFRESH": "1",
    })
    return result


def atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    Path(temporary).replace(path)


def relocate_inputs(value: object, destination: Path) -> object:
    """Rewrite historical absolute input paths into this campaign's cache link."""
    if isinstance(value, dict):
        return {key: relocate_inputs(item, destination) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate_inputs(item, destination) for item in value]
    if isinstance(value, str):
        marker = "/evaluations-v3/magnetic-smoothness/inputs"
        index = value.find(marker)
        if index >= 0:
            suffix = value[index + len(marker):]
            return str(destination / "inputs") + suffix
    return value


def validate_nibr2_protocol(manifest_path: Path, destination: Path) -> None:
    """Reject a campaign cache unless it records the validated tangent protocol."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_version") != 5:
        raise RuntimeError("NiBr2 campaign must use protocol_version=5")
    if tuple(manifest.get("tangent_angles_deg") or ()) != NIBR2_TANGENT_ANGLES:
        raise RuntimeError(
            "NiBr2 campaign must use explicit tangent angles "
            f"{list(NIBR2_TANGENT_ANGLES)}"
        )
    if tuple(manifest.get("radial_step_multipliers") or ()) != (0.1, 0.25, 0.5):
        raise RuntimeError("NiBr2 radial perturbations must retain the standard step multipliers")
    inputs = destination / "inputs"
    for profile in ("zero", "perturbations"):
        configured = Path(manifest["profiles"][profile]["input_dir"])
        if configured != inputs / profile:
            raise RuntimeError(f"NiBr2 {profile} input path is outside the isolated campaign root")


def initialize_nibr2(destination: Path) -> Path:
    manifest = destination / "manifest.json"
    inputs = destination / "inputs"
    if manifest.exists() or inputs.exists() or inputs.is_symlink():
        if not manifest.is_file() or not inputs.is_dir():
            raise RuntimeError(f"Incomplete NiBr2 campaign root: {destination}")
        validate_nibr2_protocol(manifest, destination)
    else:
        for required in (NIBR2_SPLIT_PATH, NIBR2_SOURCE_CACHE):
            if not required.is_file():
                raise FileNotFoundError(f"Missing pinned NiBr2 input: {required}")
        command = [
            str(PYTHON), str(TOOLS / "inputs.py"), "NiBr2",
            "--evaluation-root", str(destination),
            "--split-path", str(NIBR2_SPLIT_PATH),
            "--source-cache", str(NIBR2_SOURCE_CACHE),
            "--tangent-angles-deg", ",".join(f"{angle:g}" for angle in NIBR2_TANGENT_ANGLES),
            "--pilot-reference-model", NIBR2_PILOT_MODEL,
            "--pilot-window-index", "0",
        ]
        subprocess.run(command, text=True, capture_output=True, check=True, env=environment("NiBr2"))
        validate_nibr2_protocol(manifest, destination)
    for name in ("controller-logs", "controllers"):
        (destination / name).mkdir(exist_ok=True)
    return destination


def initialize(material: str) -> Path:
    destination = root(material)
    if material == "NiBr2":
        return initialize_nibr2(destination)
    source = PROJECT / "results" / material / "evaluations-v3" / "magnetic-smoothness"
    manifest = destination / "manifest.json"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source smoothness protocol: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    expected_manifest = relocate_inputs(source_manifest, destination)
    expected_text = json.dumps(expected_manifest, indent=2) + "\n"
    if not manifest.exists() or manifest.read_text(encoding="utf-8") != expected_text:
        manifest.write_text(expected_text, encoding="utf-8")
    inputs = destination / "inputs"
    if inputs.exists() or inputs.is_symlink():
        if not inputs.is_symlink() or inputs.resolve() != (source / "inputs").resolve():
            raise RuntimeError(f"Campaign inputs are not the expected immutable cache: {inputs}")
    else:
        inputs.symlink_to(source / "inputs", target_is_directory=True)
    for name in ("controller-logs", "controllers"):
        (destination / name).mkdir(exist_ok=True)
    return destination


def paired_checkpoint(material: str, run_id: str) -> bool:
    roots = (
        LEGACY / material / "runs-v3" / run_id / "outputs",
        LEGACY / material / "evaluations-v3" / "basis-short-rerun-20260927" / "runs" / run_id / "outputs",
    )
    for output_root in roots:
        for model in output_root.glob("*/model"):
            params = {path.name for path in (model / "params" / "best.pytree").glob("epoch_*")}
            states = {path.name for path in (model / "states" / "best.pytree").glob("epoch_*")}
            if params & states:
                return True
    return False


def complete_outputs(material: str, run_id: str, profile: str) -> bool:
    output_root = root(material) / "jobs" / run_id / profile / "outputs"
    if not output_root.is_dir():
        return False
    manifest = json.loads((root(material) / "manifest.json").read_text(encoding="utf-8"))
    expected = {str(record["state_id"]) for record in manifest["profiles"][profile]["records"]}
    found = {path.parent.name for path in output_root.rglob("hamiltonian_pred.h5")}
    return found == expected


def queued_job(material: str, run_id: str, profile: str) -> str | None:
    name = f"xDeepH-v3-smoothness-{material}-{run_id}-{profile}"
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, job_name = line.split("|", 1)
        if job_name == name:
            return job_id
    return None


def queued_controller(material: str, run_id: str, stage: str) -> str | None:
    name = f"xDeepH-sm-{material}-{run_id}-{stage}"
    result = subprocess.run(["squeue", "-u", "lws", "-h", "-o", "%i|%j"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        job_id, job_name = line.split("|", 1)
        if job_name == name:
            return job_id
    return None


def submit_infer(material: str, run_id: str, profile: str) -> str | None:
    destination = root(material) / "jobs" / run_id / profile
    if destination.exists():
        job_id = queued_job(material, run_id, profile)
        if job_id:
            return job_id
        if complete_outputs(material, run_id, profile):
            return None
        raise RuntimeError(f"Existing incomplete inference directory: {destination}")
    subprocess.run(
        [str(PYTHON), str(TOOLS / "infer.py"), material, run_id, profile, "--test-only"],
        text=True,
        capture_output=True,
        env=environment(material),
        check=True,
    )
    result = subprocess.run(
        ["sbatch", "--parsable", str(destination / "submit.sh")],
        text=True,
        capture_output=True,
        check=True,
    )
    match = re.search(r"(\d+)\s*$", result.stdout)
    if not match:
        raise RuntimeError(f"Unexpected inference submission response: {result.stdout!r}")
    return match.group(1)


def controller_path(material: str, run_id: str, stage: str) -> Path:
    return root(material) / "controllers" / f"{run_id}-{stage}.sbatch"


def write_controller(material: str, run_id: str, stage: str, *, overwrite: bool = False) -> Path:
    destination = controller_path(material, run_id, stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    logs = root(material) / "controller-logs"
    score_directives = ""
    score_environment = ""
    if stage in SCORE_STAGES:
        score_directives = f"""#SBATCH --nodelist={SCORE_NODE}
#SBATCH --cpus-per-task=1
#SBATCH --mem={SCORE_MEMORY}
"""
        score_environment = 'export CUDA_VISIBLE_DEVICES=""\n'
    text = f"""#!/bin/bash
#SBATCH --job-name=xDeepH-sm-{material}-{run_id}-{stage}
#SBATCH --partition=gpu
#SBATCH --time=00:15:00
{score_directives}#SBATCH --chdir={PROJECT}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
set -euo pipefail
{score_environment}export MPLCONFIGDIR={PROJECT}/tmp/matplotlib
export SMOOTHNESS_EVALUATION_ROOT={root(material)}
export XDEEPH_TOOLS_ROOT={TOOLS}
export SMOOTHNESS_SKIP_ACCURACY_GATE=1
export SMOOTHNESS_SKIP_INDEX_REFRESH=1
exec {PYTHON} {TOOLS}/new_trains_campaign.py {stage} {material} {run_id}
"""
    if destination.exists() and destination.read_text(encoding="utf-8") != text and not overwrite:
        raise RuntimeError(f"Existing controller differs: {destination}")
    destination.write_text(text, encoding="utf-8")
    destination.chmod(0o755)
    return destination


def submit_stage(material: str, run_id: str, stage: str, dependency: str | None = None, *, overwrite: bool = False) -> str:
    script = write_controller(material, run_id, stage, overwrite=overwrite)
    subprocess.run(["sbatch", "--test-only", str(script)], text=True, capture_output=True, check=True)
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterok:{dependency}")
    command.append(str(script))
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected controller submission response: {result.stdout!r}")
    return job_id


def record(material: str, run_id: str, **values: object) -> None:
    path = root(material) / "controllers" / f"{run_id}.json"
    previous: dict[str, object] = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    previous.update(values)
    previous["material"] = material
    previous["run_id"] = run_id
    previous["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(path, previous)


def recovery_record(material: str, run_id: str, stage: str, previous_job: str, replacement_job: str, dependency_job: str | None) -> None:
    path = root(material) / "controllers" / f"{run_id}.json"
    previous: dict[str, object] = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    history = previous.get("recovery_history", [])
    if not isinstance(history, list):
        raise RuntimeError(f"Invalid recovery_history in {path}")
    history.append({
        "stage": stage,
        "previous_job": previous_job,
        "replacement_job": replacement_job,
        "dependency_job": dependency_job,
        "recovered_at": datetime.now(timezone.utc).isoformat(),
    })
    controller_key = stage.replace("-", "_") + "_controller"
    record(material, run_id, recovery_history=history, **{controller_key: replacement_job})


def is_complete(material: str, run_id: str) -> bool:
    path = root(material) / "controllers" / f"{run_id}.json"
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8")).get("status") == "complete"


def resubmit_score(material: str, run_id: str, stage: str, previous_job: str, dependency_job: str | None = None) -> str:
    if stage not in SCORE_STAGES:
        raise ValueError(f"Only score controllers may be resubmitted: {stage}")
    if not previous_job.isdigit() or (dependency_job is not None and not dependency_job.isdigit()):
        raise ValueError("previous_job and dependency_job must be numeric Slurm job IDs")
    if is_complete(material, run_id):
        raise RuntimeError(f"Smoothness evaluation is already complete for {material}/{run_id}")
    profile = "zero" if stage == "zero-score" else "perturbations"
    if not complete_outputs(material, run_id, profile):
        raise RuntimeError(f"Cannot resubmit {stage}; {profile} inference is incomplete")
    active = queued_controller(material, run_id, stage)
    if active:
        raise RuntimeError(f"{stage} is already queued as job {active}")
    job_id = submit_stage(material, run_id, stage, dependency_job, overwrite=True)
    recovery_record(material, run_id, stage, previous_job, job_id, dependency_job)
    return job_id


def retry_launch(material: str, run_id: str, previous_job: str, dependency_job: str | None = None) -> str:
    if not previous_job.isdigit() or (dependency_job is not None and not dependency_job.isdigit()):
        raise ValueError("previous_job and dependency_job must be numeric Slurm job IDs")
    initialize(material)
    if is_complete(material, run_id):
        raise RuntimeError(f"Smoothness evaluation is already complete for {material}/{run_id}")
    if not paired_checkpoint(material, run_id):
        raise RuntimeError(f"No paired best checkpoint for {material}/{run_id}")
    active = queued_controller(material, run_id, "launch") or queued_job(material, run_id, "zero")
    if active:
        raise RuntimeError(f"Launch or zero inference is already queued as job {active}")
    zero_directory = root(material) / "jobs" / run_id / "zero"
    if zero_directory.exists():
        if complete_outputs(material, run_id, "zero"):
            raise RuntimeError("Zero inference is complete; resubmit zero-score instead")
        raise RuntimeError(f"Existing incomplete zero inference directory: {zero_directory}")
    job_id = submit_stage(material, run_id, "launch", dependency_job, overwrite=True)
    recovery_record(material, run_id, "launch", previous_job, job_id, dependency_job)
    record(material, run_id, status="launch-retried")
    return job_id


def launch(material: str, run_id: str) -> None:
    initialize(material)
    if not paired_checkpoint(material, run_id):
        raise RuntimeError(f"No paired best checkpoint for {material}/{run_id}")
    zero = submit_infer(material, run_id, "zero")
    after_zero = submit_stage(material, run_id, "zero-score", zero) if zero else submit_stage(material, run_id, "zero-score")
    record(material, run_id, zero_infer=zero, zero_score_controller=after_zero, status="zero-submitted")
    print(after_zero)


def zero_score(material: str, run_id: str) -> None:
    if not complete_outputs(material, run_id, "zero"):
        raise RuntimeError(f"Zero inference is incomplete for {material}/{run_id}")
    subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id, "--zero-only"], env=environment(material), check=True)
    perturbations = submit_infer(material, run_id, "perturbations")
    after_perturbations = submit_stage(material, run_id, "final-score", perturbations) if perturbations else submit_stage(material, run_id, "final-score")
    record(material, run_id, perturbation_infer=perturbations, final_score_controller=after_perturbations, status="perturbations-submitted")
    print(after_perturbations)


def final_score(material: str, run_id: str) -> None:
    if not complete_outputs(material, run_id, "perturbations"):
        raise RuntimeError(f"Perturbation inference is incomplete for {material}/{run_id}")
    subprocess.run([str(PYTHON), str(TOOLS / "score.py"), material, run_id], env=environment(material), check=True)
    record(material, run_id, status="complete")


def submit_launch(material: str, run_id: str, train_job: str | None = None) -> None:
    initialize(material)
    controller = submit_stage(material, run_id, "launch", train_job)
    status = "waiting-for-training" if train_job else "launch-submitted"
    values: dict[str, object] = {"launch_controller": controller, "status": status}
    if train_job:
        values["training_job"] = train_job
    record(material, run_id, **values)
    print(controller)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("initialize", "launch", "submit-launch", "zero-score", "final-score", "resubmit-score", "retry-launch"))
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--train-job")
    parser.add_argument("--stage", choices=tuple(sorted(SCORE_STAGES)))
    parser.add_argument("--previous-job")
    parser.add_argument("--dependency-job")
    args = parser.parse_args()
    if args.command == "initialize":
        if args.run_id:
            parser.error("initialize takes only a material")
        print(initialize(args.material))
        return
    if not args.run_id:
        parser.error("this command requires run_id")
    if args.command == "launch":
        launch(args.material, args.run_id)
    elif args.command == "submit-launch":
        if args.train_job and not args.train_job.isdigit():
            parser.error("--train-job must be a numeric Slurm job ID")
        submit_launch(args.material, args.run_id, args.train_job)
    elif args.command == "resubmit-score":
        if not args.stage or not args.previous_job:
            parser.error("resubmit-score requires --stage and --previous-job")
        print(resubmit_score(args.material, args.run_id, args.stage, args.previous_job, args.dependency_job))
    elif args.command == "retry-launch":
        if not args.previous_job:
            parser.error("retry-launch requires --previous-job")
        print(retry_launch(args.material, args.run_id, args.previous_job, args.dependency_job))
    elif args.command == "zero-score":
        zero_score(args.material, args.run_id)
    else:
        final_score(args.material, args.run_id)


if __name__ == "__main__":
    main()
