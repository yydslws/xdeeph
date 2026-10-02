#!/share/lws/environments/deeph/bin/python
"""Prepare one isolated v3 magnetic-smoothness inference job."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import copy
import io
import json
import os
import re
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

import numpy as np


from common.paths import project_root, checkpoint_binding, input_path, file_sha256

PROJECT_ROOT = project_root()
ROOT = PROJECT_ROOT / "runs"
SHARE_ROOT = PROJECT_ROOT / "results"
DEEPh = Path(os.environ.get("DEEPh_BIN", "/share/lws/environments/deeph/bin/deeph"))
COMMON_GRAPH_FIELDS = ("structure_id", "lattice", "x", "pos", "edge_index", "edge_attr", "edge_key", "label", "shape_mask", "mask", "magmom")


def evaluation_root(material: str) -> Path:
    configured = os.environ.get("SMOOTHNESS_EVALUATION_ROOT")
    if configured:
        return Path(configured)
    return SHARE_ROOT / material / "evaluations-v3" / "magnetic-smoothness"


def graph_type(material: str) -> str:
    return "HwithM" if material == "CrI3" else "HSwithM"


def latest_model(material: str, run_id: str) -> Path:
    binding = checkpoint_binding(material, run_id, PROJECT_ROOT)
    return compatible_model(material, run_id, Path(binding["model_path"]))


def paired_checkpoint(model: Path) -> bool:
    params = {path.name for path in (model / "params" / "best.pytree").glob("epoch_*")}
    states = {path.name for path in (model / "states" / "best.pytree").glob("epoch_*")}
    return bool(params & states)


def compatible_model(material: str, run_id: str, model: Path) -> Path:
    """Use a private model copy for the NiBr2 virtual-data workaround."""
    if material != "NiBr2":
        return model
    source_config = model / "train.toml"
    if not source_config.is_file():
        raise FileNotFoundError(f"Missing model train.toml: {source_config}")
    source_text = source_config.read_text(encoding="utf-8")
    source_value = tomllib.loads(source_text)
    if "vr_focus_size" in source_value.get("model", {}).get("advanced", {}):
        return model
    destination = PROJECT_ROOT / "tmp/runtime-models" / material / f"{run_id}-model"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model, destination, copy_function=shutil.copy2)
    target_config = destination / "train.toml"
    target_text = target_config.read_text(encoding="utf-8")
    source_files = {p.relative_to(model): p for p in model.rglob('*') if p.is_file() and p != source_config}
    target_files = {p.relative_to(destination): p for p in destination.rglob('*') if p.is_file() and p != target_config}
    if source_files.keys() != target_files.keys() or any(
        file_sha256(source_files[key]) != file_sha256(target_files[key]) for key in source_files):
        raise RuntimeError(f"Runtime checkpoint identity differs from retained source: {destination}")
    if any((source_files[key].stat().st_dev, source_files[key].stat().st_ino) ==
           (target_files[key].stat().st_dev, target_files[key].stat().st_ino) for key in source_files):
        raise RuntimeError(f"Runtime checkpoint shares retained inode: {destination}")
    if "vr_focus_size" not in tomllib.loads(target_text).get("model", {}).get("advanced", {}):
        marker = "[model.advanced]\n"
        if marker not in target_text:
            raise RuntimeError(f"Missing model.advanced section: {target_config}")
        target_config.write_text(target_text.replace(marker, marker + "vr_focus_size = 256\n", 1), encoding="utf-8")
    expected = tomllib.loads(source_text)
    expected["model"]["advanced"]["vr_focus_size"] = 256
    if tomllib.loads(target_config.read_text()) != expected:
        raise RuntimeError(f"Runtime model configuration differs beyond the approved adapter: {destination}")
    return destination


def profile_graph_path(manifest: dict, profile: str) -> Path:
    profile_data = manifest["profiles"][profile]
    dataset = profile_data["dataset_name"]
    expected = Path(profile_data["input_dir"]) / "graph" / f"{dataset}.infer-{manifest['graph_type']}.memory.npz"
    actual = Path(profile_data["graph_path"])
    if actual != expected:
        raise RuntimeError(f"Infer graph path mismatch: expected {expected}, got {actual}")
    return input_path(actual, PROJECT_ROOT)


def structure_records(manifest: dict, profile: str, structure_id: str) -> list[tuple[int, dict]]:
    return [(index, row) for index, row in enumerate(manifest["profiles"][profile]["records"])
            if str(row["source_id"]) == str(structure_id)]


def structure_manifest(manifest: dict, profile: str, structure_id: str, graph_path: Path) -> dict:
    """Return a validation manifest view containing one structure's states."""
    selected = [row for _, row in structure_records(manifest, profile, structure_id)]
    if not selected:
        raise RuntimeError(f"No {profile} records for structure {structure_id}")
    result = copy.deepcopy(manifest)
    result["profiles"] = {profile: {
        **manifest["profiles"][profile], "input_dir": str(graph_path.parent.parent),
        "graph_path": str(graph_path),
        "state_count": len(selected), "records": selected,
    }}
    return result


def slice_graph_cache(source: Path, destination: Path, indices: list[int], state_ids: list[str]) -> Path:
    """Create an ephemeral DeepH graph cache containing selected graph records."""
    if len(indices) != len(state_ids):
        raise ValueError("Graph indices and state IDs must have matching lengths")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as source_zip, zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as target_zip:
        for info in source_zip.infolist():
            name = info.filename
            prefix = name.split(":", 1)[0]
            if prefix.isdigit() or name.startswith("__num_graphs__") or name.startswith("__info__:node_num_list") \
                    or name.startswith("__info__:edge_num_list") or name.startswith("__info__:structure_num") \
                    or name.startswith("__info__:all_structure_id"):
                continue
            target_zip.writestr(name, source_zip.read(name))
        # np.save writes a small, portable .npy header; avoid pickle/object arrays.
        def npy_bytes(value: np.ndarray) -> bytes:
            buffer = io.BytesIO()
            np.save(buffer, value, allow_pickle=False)
            return buffer.getvalue()
        target_zip.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(indices), dtype=np.int64)))
        for new_index, source_index in enumerate(indices):
            graph_type = source.name.split(".infer-", 1)[1].split(".", 1)[0] if ".infer-" in source.name else "HwithM"
            for field in required_graph_fields({"graph_type": graph_type}):
                entry = f"{source_index}:{field}.npy"
                if entry not in source_zip.namelist():
                    raise RuntimeError(f"Missing graph field {entry} in {source}")
                value = archive_array(source_zip, entry)
                if field == "structure_id":
                    value = np.asarray(state_ids[new_index])
                target_zip.writestr(f"{new_index}:{field}.npy", npy_bytes(value))
        target_zip.writestr("__info__:node_num_list.npy", npy_bytes(np.asarray([
            archive_array(source_zip, f"{index}:x.npy").shape[0] for index in indices], dtype=np.int64)))
        target_zip.writestr("__info__:edge_num_list.npy", npy_bytes(np.asarray([
            archive_array(source_zip, f"{index}:edge_index.npy").shape[1] for index in indices], dtype=np.int64)))
        target_zip.writestr("__info__:structure_num.npy", npy_bytes(np.asarray(len(indices), dtype=np.int64)))
        target_zip.writestr("__info__:all_structure_id.npy", npy_bytes(np.asarray(state_ids)))
    return destination


def cleanup_structure_cache(directory: Path, graph_path: Path | None = None) -> None:
    """Remove only the ephemeral graph cache created for one structure."""
    inputs = directory / "inputs"
    candidates = list(inputs.glob("graph/*.infer-*.memory.npz"))
    if graph_path is None and len(candidates) > 1:
        raise RuntimeError(f"Multiple inference caches require explicit cleanup: {candidates}")
    candidate = graph_path or (candidates[0] if candidates else None)
    if candidate is None:
        return
    if not candidate.is_file() or candidate.is_symlink():
        raise RuntimeError(f"Refusing to remove unsafe inference cache: {candidate}")
    candidate.unlink()
    current = candidate.parent
    while current != directory and current.is_dir():
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def archive_array(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def required_graph_fields(manifest: dict) -> tuple[str, ...]:
    fields = manifest.get("graph_fields")
    if fields is not None:
        return tuple(str(field) for field in fields)
    if manifest.get("graph_type") == "HSwithM":
        return COMMON_GRAPH_FIELDS + ("overlap",)
    return COMMON_GRAPH_FIELDS


def preflight_profile(manifest: dict, material: str, profile: str) -> Path:
    """Fail before submission unless the cache matches DeepH's infer contract."""
    if manifest.get("material") != material:
        raise RuntimeError("Manifest material mismatch")
    profile_data = manifest["profiles"][profile]
    graph = profile_graph_path(manifest, profile)
    if not graph.is_file():
        raise FileNotFoundError(f"Missing infer graph cache: {graph}")
    records = profile_data["records"]
    with zipfile.ZipFile(graph) as archive:
        graph_count = int(archive_array(archive, "__num_graphs__.npy"))
        state_ids = [str(value) for value in archive_array(archive, "__info__:all_structure_id.npy")]
        fields = required_graph_fields(manifest)
        missing = [
            f"{index}:{field}.npy"
            for index in range(graph_count)
            for field in fields
            if f"{index}:{field}.npy" not in archive.namelist()
        ]
        if missing:
            raise RuntimeError(f"Missing required infer graph fields: {', '.join(missing[:5])}")
    expected_ids = [str(record["state_id"]) for record in records]
    if graph_count != len(records) or graph_count != int(profile_data["state_count"]):
        raise RuntimeError(f"Infer graph state count mismatch for {profile}")
    if state_ids != expected_ids:
        raise RuntimeError(f"Infer graph state IDs mismatch for {profile}")
    return graph


def config_text(material: str, run_id: str, profile: str, output: Path, model: Path,
                *, inputs_dir: Path | None = None, dataset: str | None = None) -> str:
    inputs = inputs_dir or evaluation_root(material) / "inputs" / profile
    dataset = dataset or f"{material}-magnetic-smoothness-{profile}"
    epoch = checkpoint_binding(material, run_id, PROJECT_ROOT)["checkpoint_epoch"]
    return f'''[system]
note = "v3 magnetic smoothness {material} {run_id} {profile}"
device = "gpu*1"
float_type = "fp32"
random_seed = 42
log_level = "info"
jax_memory_preallocate_percent = 75

[data]
inputs_dir = "{inputs}"
outputs_dir = "{output}"

[data.dft]
data_dir_depth = 0
validation_check = false

[data.graph]
dataset_name = "{dataset}"
graph_type = "{graph_type(material)}"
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
model_dir = "{model}"
load_model_type = "best"
load_model_epoch = {epoch}
diffusion_iterations = 2

[process.infer]
strategy = "standard"
output_into = "to_output"
standardize_gauge = false
target_symmetrize = true
vr_grid_energy_cutoff = -1.0
'''


def submit_text(material: str, run_id: str, profile: str, directory: Path,
                structure_id: str | None = None) -> str:
    suffix = ""
    if structure_id is not None:
        label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(structure_id))
        suffix = f"-{label[-12:]}"
    return f'''#!/bin/bash
#SBATCH --job-name=xDeepH-v3-smoothness-{material}-{run_id}-{profile}{suffix}
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir={directory}
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --output=/share/lws/slurm/%x-%j.out
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
mkdir -p "{directory}/outputs" "{directory}/logs"
{DEEPh} infer "{directory}/config.toml"
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("run_id")
    parser.add_argument("profile", choices=("zero", "perturbations", "full_rotation", "local_tangent"))
    parser.add_argument("--structure-id")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    root = evaluation_root(args.material)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if args.profile == "perturbations" and not (root / "zero-consistency.csv").exists():
        raise RuntimeError("Zero consistency must be recorded before perturbation inference")
    if args.structure_id:
        selected = structure_records(manifest, args.profile, args.structure_id)
        source_graph = profile_graph_path(manifest, args.profile)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.structure_id))
        destination = root / "jobs" / args.run_id / args.profile / f"structure-{slug}"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        graph = destination / "inputs" / "graph" / source_graph.name
        if not graph.exists():
            slice_graph_cache(source_graph, graph, [index for index, _ in selected],
                              [str(row["state_id"]) for _, row in selected])
        manifest = structure_manifest(manifest, args.profile, args.structure_id, graph)
        profile_input = graph.parent.parent
        profile_dataset = manifest["profiles"][args.profile]["dataset_name"]
    else:
        preflight_profile(manifest, args.material, args.profile)
        destination = root / "jobs" / args.run_id / args.profile
        profile_input = None
        profile_dataset = None
    preflight_profile(manifest, args.material, args.profile)
    if not args.structure_id and destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    (root / "jobs" / args.run_id / args.profile / "outputs").mkdir(parents=True, exist_ok=True)
    (destination / "logs").mkdir()
    model = latest_model(args.material, args.run_id)
    output = root / "jobs" / args.run_id / args.profile / "outputs"
    (destination / "config.toml").write_text(config_text(args.material, args.run_id, args.profile, output, model,
                                                          inputs_dir=profile_input, dataset=profile_dataset), encoding="utf-8")
    script = destination / "submit.sh"
    script.write_text(submit_text(args.material, args.run_id, args.profile, destination, args.structure_id), encoding="utf-8")
    script.chmod(0o755)
    check = subprocess.run([str(DEEPh), "infer", "--dry-run", str(destination / "config.toml")], text=True, capture_output=True)
    (destination / "logs" / "dry-run.log").write_text(check.stdout + check.stderr, encoding="utf-8")
    if check.returncode:
        raise RuntimeError(f"Inference dry-run failed; see {destination}/logs/dry-run.log")
    if args.submit:
        command = ["sbatch"]
        node = os.environ.get("SMOOTHNESS_NODELIST")
        if node:
            command.append(f"--nodelist={node}")
        command.append(str(script))
        response = subprocess.run(command, cwd=destination, text=True, capture_output=True, check=True)
        job = re.search(r"(\d+)$", response.stdout.strip())
        if not job:
            raise RuntimeError(f"Unexpected sbatch response: {response.stdout}")
        print(job.group(1))


if __name__ == "__main__":
    main()
