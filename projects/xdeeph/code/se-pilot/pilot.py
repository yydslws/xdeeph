#!/home/lws/software/env/DeepH-pack-v2/bin/python
"""Prepare, submit, and score the isolated legacy CrI3 SE pilot."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path("/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot")
DEEPh = Path("/home/lws/software/env/DeepH-pack-v2/bin/deeph")
INPUT_BUILDER = Path("/share/lws/projects/xdeeph/code/CrI3/smoothness/batch_screen/prepare_batch_inputs.py")
SCORE = ROOT / "score.py"
MODELS = {
    "baseline": {
        "val_mae": 1.031609e-4,
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs/baseline/outputs/2026-09-19_19-12-21/model",
    },
    "batch-4": {
        "val_mae": 9.674679e-5,
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs/batch-4/outputs/2026-09-20_12-42-07/model",
    },
    "blocks-5": {
        "val_mae": 9.667159e-5,
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs/blocks-5/outputs/2026-09-21_08-49-30/model",
    },
    "irreps-medium-wide": {
        "val_mae": 9.317281e-5,
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs/irreps-medium-wide/outputs/2026-09-23_10-19-31/model",
    },
    "irreps-wide": {
        "val_mae": 9.031568e-5,
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs/irreps-wide/outputs/2026-09-23_01-10-34/model",
    },
}


def config_text(model_dir: Path, input_dir: Path, output_dir: Path, note: str) -> str:
    return f'''[system]
note = "legacy CrI3 SE pilot {note}"
device = "gpu*1"
float_type = "fp32"
random_seed = 42
log_level = "info"
jax_memory_preallocate_percent = 75

[data]
inputs_dir = "{input_dir}"
outputs_dir = "{output_dir}"

[data.dft]
data_dir_depth = 0
validation_check = false

[data.graph]
dataset_name = "CrI3-smooth-batch"
graph_type = "HwithM"
storage_type = "memory"
disk_shards_num = 1
disk_shards_indices = []
disk_mem_buffer_size = 2048
parallel_num = -1
only_save_graph = false

[data.dataloader]
sampler_type = "by_structure"
batch_size = 1
multi_way_jit_num = 1
edge_budget = 8192
budget_structure_num = 1024
async_loading = false
num_workers = 0
buffer_size = 0

[model]
model_dir = "{model_dir}"
load_model_type = "best"
load_model_epoch = -1
diffusion_iterations = 2

[process.infer]
strategy = "standard"
output_into = "to_output"
standardize_gauge = false
target_symmetrize = true
vr_grid_energy_cutoff = -1.0
'''


def submit_text(directory: Path, model_id: str, profile: str) -> str:
    return f'''#!/bin/bash
#SBATCH --job-name=se-CrI3-{model_id}-{profile}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=50:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir={directory}
#SBATCH --output={directory}/logs/slurm-%j.out
#SBATCH --error={directory}/logs/slurm-%j.err
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{directory}/outputs" "{directory}/logs"
{DEEPh} infer "{directory}/config.toml"
'''


def write_job(model_id: str, profile: str, input_profile: str) -> None:
    directory = ROOT / "models" / model_id / profile
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "outputs").mkdir()
    (directory / "logs").mkdir()
    config = config_text(
        Path(MODELS[model_id]["model_dir"]),
        ROOT / "inputs" / input_profile,
        directory / "outputs",
        f"{model_id} {profile}",
    )
    (directory / "config.toml").write_text(config, encoding="utf-8")
    script = directory / "submit.sh"
    script.write_text(submit_text(directory, model_id, profile), encoding="utf-8")
    script.chmod(0o755)


def prepare() -> None:
    if ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot root: {ROOT}")
    if not DEEPh.is_file() or not INPUT_BUILDER.is_file():
        raise FileNotFoundError("DeepH-pack-v2 or the reviewed input builder is unavailable")
    ROOT.mkdir(parents=True)
    source_root = Path(__file__).resolve().parent
    for name in ("pilot.py", "score.py", "test_score.py"):
        shutil.copy2(source_root / name, ROOT / name)
        (ROOT / name).chmod(0o755)
    (ROOT / "control").mkdir()
    for name in ("after-zero.sh", "after-perturb.sh"):
        destination = ROOT / "control" / name
        shutil.copy2(source_root / "control" / name, destination)
        destination.chmod(0o755)
    (ROOT / "control" / "logs").mkdir()
    subprocess.run([str(DEEPh.parent / "python"), str(INPUT_BUILDER), "--root", str(ROOT), "--structure-id", "32_6"], check=True)
    split_path = Path("/share/lws/projects/xdeeph/code/CrI3/runs/baseline/outputs/2026-09-19_19-12-21/dataset_split.json")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if "32_6" not in split.get("validate", []):
        raise RuntimeError("32_6 is not present in the legacy CrI3 validation split")
    for model_id in MODELS:
        write_job(model_id, "zero", "zero_repeat")
        write_job(model_id, "perturb", "screen")
        inspected = subprocess.run(
            [str(DEEPh), "model", "inspect", str(MODELS[model_id]["model_dir"])],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log = ROOT / "models" / model_id / "zero" / "logs" / "model-inspect.log"
        log.write_text(inspected.stdout, encoding="utf-8")
        if inspected.returncode:
            raise RuntimeError(f"v2 cannot inspect {model_id}; see {log}")
    representative = ROOT / "models" / "baseline" / "zero"
    check = subprocess.run(
        [str(DEEPh), "infer", "--dry-run", str(representative / "config.toml")],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    dry_log = representative / "logs" / "dry-run.log"
    dry_log.write_text(check.stdout, encoding="utf-8")
    if check.returncode:
        raise RuntimeError(f"Representative inference dry-run failed; see {dry_log}")
    manifest_path = ROOT / "batch_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "pilot_version": 1,
        "runtime": "DeepH-pack-v2",
        "runtime_executable": str(DEEPh),
        "validation_split": str(split_path),
        "validation_membership_verified": True,
        "models": {model_id: {"val_mae": data["val_mae"], "budget": 44000, "model_dir": data["model_dir"]} for model_id, data in MODELS.items()},
        "metric": {
            "name": "Smoothness Error",
            "epsilon": 1e-12,
            "definition": "||D1%-D5%||F / (0.5*(||D1%||F+||D5%||F)+epsilon)",
            "main_aggregation": "arithmetic mean over radial, tangent_1, tangent_2 for structure 32_6",
            "snr_reliable_min": 10.0,
            "unreliable_policy": "retained in SE and marked only",
        },
    })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def submit(script: Path, dependency: str | None = None) -> str:
    command = ["sbatch"]
    if dependency:
        command.append(f"--dependency={dependency}")
    command.append(str(script))
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    match = re.search(r"(\d+)$", result.stdout.strip())
    if not match:
        raise RuntimeError(f"Unexpected sbatch output: {result.stdout!r}")
    return match.group(1)


def write_job_ids(data: dict) -> None:
    (ROOT / "job-ids.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def submit_zero() -> None:
    if not (ROOT / "batch_manifest.json").exists():
        raise RuntimeError("Pilot must be prepared before submission")
    zero = {model_id: submit(ROOT / "models" / model_id / "zero" / "submit.sh") for model_id in MODELS}
    controller = submit(ROOT / "control" / "after-zero.sh", "afterok:" + ":".join(zero.values()))
    write_job_ids({"zero": zero, "after_zero": controller, "perturb": {}, "after_perturb": None})
    print(json.dumps({"zero": zero, "after_zero": controller}, indent=2))


def submit_perturb_and_final() -> None:
    if not (ROOT / "noise-floor.csv").exists():
        raise RuntimeError("Zero-noise floor is required before perturbation submission")
    ids_path = ROOT / "job-ids.json"
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if ids.get("perturb"):
        raise RuntimeError("Perturbation jobs were already submitted")
    perturb = {model_id: submit(ROOT / "models" / model_id / "perturb" / "submit.sh") for model_id in MODELS}
    final = submit(ROOT / "control" / "after-perturb.sh", "afterok:" + ":".join(perturb.values()))
    ids["perturb"], ids["after_perturb"] = perturb, final
    write_job_ids(ids)
    print(json.dumps({"perturb": perturb, "after_perturb": final}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit-zero", "submit-perturb-and-final", "score-zero", "score"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "submit-zero":
        submit_zero()
    elif args.command == "submit-perturb-and-final":
        submit_perturb_and_final()
    else:
        subprocess.run([str(SCORE), "--zero-only" if args.command == "score-zero" else "--score"], check=True)


if __name__ == "__main__":
    main()
