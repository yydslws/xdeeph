#!/usr/bin/env python3
"""Run and compare fixed-magnitude CrI3 onsite rotation trajectories."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


SHARE = Path("/share/lws/projects/xdeeph/legacy")
BASE = SHARE / "CrI3/evaluations-v3/magnetic-onsite-circle"
ROOT = SHARE / "CrI3/evaluations-v3/magnetic-onsite-circle-model-comparison"
DEEPH = Path("/share/lws/environments/deeph/bin/deeph")
PYTHON = Path("/share/lws/environments/deeph/bin/python")
NODE = "qdd10nb24a10g1"
CLOSURE_TOLERANCE = 7.629e-6
SPECS = {
    "wide-batch-4": {
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs-v3/wide-batch-4/outputs/2026-09-24_20-35-04/model",
        "se_tangent": 2.116306494e-3,
    },
    "basis-bessel-c4": {
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs-v3/basis-bessel-c4/outputs/2026-09-26_22-08-58/model",
        "se_tangent": 2.135454605e-3,
    },
    "basis-gaussian-c6": {
        "model_dir": "/share/lws/projects/xdeeph/code/CrI3/runs-v3/basis-gaussian-c6/outputs/2026-09-26_14-10-56/model",
        "se_tangent": 2.998990640e-3,
    },
}


def base_manifest() -> dict:
    path = BASE / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing source circle manifest: {path}")
    manifest = json.loads(path.read_text())
    if len(manifest["records"]) != 73 or manifest["step_deg"] != 5:
        raise RuntimeError("The source circle cache is not the expected 73-state five-degree protocol")
    if manifest["source_structure_id"] != "32_6" or manifest["target_index"] != 0 or manifest["orbital_index"] != 11:
        raise RuntimeError("The source circle cache does not match the fixed comparison protocol")
    return manifest


def config(model_dir: Path, output_dir: Path, model_id: str) -> str:
    return f'''[system]
note = "CrI3 onsite rotation comparison: {model_id}"
device = "gpu*1"
float_type = "fp32"
random_seed = 42
log_level = "info"
jax_memory_preallocate_percent = 75

[data]
inputs_dir = "{BASE / 'inputs'}"
outputs_dir = "{output_dir}"

[data.dft]
data_dir_depth = 0
validation_check = false

[data.graph]
dataset_name = "CrI3-magnetic-onsite-circle"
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


def init() -> None:
    source = base_manifest()
    if ROOT.exists() and any(ROOT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite experiment root: {ROOT}")
    ROOT.mkdir(parents=True)
    for model_id, spec in SPECS.items():
        model_dir = Path(spec["model_dir"])
        if not model_dir.is_dir():
            raise FileNotFoundError(model_dir)
        work = ROOT / model_id
        (work / "logs").mkdir(parents=True)
        (work / "infer.toml").write_text(config(model_dir, work / "outputs", model_id))
    metadata = {
        "protocol": {
            "material": "CrI3",
            "source_cache": str(BASE / "inputs/graph/CrI3-magnetic-onsite-circle.infer-HwithM.memory.npz"),
            "structure_id": source["source_structure_id"],
            "target_cr_index": source["target_index"],
            "orbital_index": source["orbital_index"],
            "spin_indices": [source["spin_up_index"], source["spin_down_index"]],
            "angles_deg": [record["angle_deg"] for record in source["records"]],
            "closure_tolerance": CLOSURE_TOLERANCE,
        },
        "models": SPECS,
    }
    (ROOT / "comparison-manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    verify_inputs()


def verify_inputs() -> None:
    source = base_manifest()
    graph = Path(source["graph_path"])
    if not graph.is_file():
        raise FileNotFoundError(graph)
    for model_id in SPECS:
        cfg = ROOT / model_id / "infer.toml"
        if not cfg.is_file():
            raise FileNotFoundError(cfg)
        text = cfg.read_text()
        if str(BASE / "inputs") not in text or str(ROOT / model_id / "outputs") not in text:
            raise RuntimeError(f"Unexpected inference paths in {cfg}")


def onsite_block(path: Path, target: int) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        pairs = handle["atom_pairs"][:]
        selected = np.flatnonzero((pairs[:, :3] == 0).all(axis=1) & (pairs[:, 3] == target) & (pairs[:, 4] == target))
        if len(selected) != 1:
            raise RuntimeError(f"Expected one Cr({target}) onsite block in {path}, found {selected.tolist()}")
        edge = int(selected[0])
        start, end = int(handle["chunk_boundaries"][edge]), int(handle["chunk_boundaries"][edge + 1])
        shape = tuple(int(value) for value in handle["chunk_shapes"][edge])
        if shape != (28, 28):
            raise RuntimeError(f"Expected a 28x28 onsite block in {path}, found {shape}")
        return np.asarray(handle["entries"][start:end]).reshape(shape)


def output_paths(model_id: str, records: list[dict]) -> dict[str, Path]:
    found = {path.parent.name: path for path in (ROOT / model_id / "outputs").rglob("hamiltonian_pred.h5")}
    expected = {record["state_id"] for record in records}
    if set(found) != expected:
        missing = sorted(expected - set(found))
        extra = sorted(set(found) - expected)
        raise RuntimeError(f"{model_id}: output mismatch; missing={missing[:3]}, extra={extra[:3]}")
    return found


def analyze(model_id: str) -> None:
    source = base_manifest()
    if model_id not in SPECS:
        raise KeyError(model_id)
    paths = output_paths(model_id, source["records"])
    up, down = int(source["spin_up_index"]), int(source["spin_down_index"])
    rows = []
    max_hermitian = 0.0
    for record in source["records"]:
        block = onsite_block(paths[record["state_id"]], int(source["target_index"]))
        h_ud, h_du = block[up, down], block[down, up]
        hermitian = float(abs(h_du - np.conj(h_ud)))
        max_hermitian = max(max_hermitian, hermitian)
        rows.append({
            "angle_deg": float(record["angle_deg"]),
            "state_id": record["state_id"],
            "h_x": float(np.real(h_ud)),
            "h_y": float(-np.imag(h_ud)),
            "hermitian_error": hermitian,
        })
    closure = max(abs(rows[0]["h_x"] - rows[-1]["h_x"]), abs(rows[0]["h_y"] - rows[-1]["h_y"]))
    if max_hermitian > CLOSURE_TOLERANCE or closure > CLOSURE_TOLERANCE:
        raise RuntimeError(f"{model_id}: Hermitian={max_hermitian:.3e}, closure={closure:.3e}")
    work = ROOT / model_id
    with (work / "onsite_circle.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (work / "onsite_circle.json").write_text(json.dumps({
        "model_id": model_id,
        "point_count": len(rows),
        "max_hermitian_error": max_hermitian,
        "closure_error": closure,
        "closure_tolerance": CLOSURE_TOLERANCE,
        "se_tangent": SPECS[model_id]["se_tangent"],
    }, indent=2) + "\n")


def collect() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    source = base_manifest()
    records = source["records"]
    payload = {}
    for model_id in SPECS:
        path = ROOT / model_id / "onsite_circle.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        data = np.genfromtxt(path, delimiter=",", names=True)
        if len(data) != 73 or not np.array_equal(data["angle_deg"], np.arange(0, 361, 5)):
            raise RuntimeError(f"Invalid curve rows for {model_id}")
        payload[model_id] = data
    all_x = np.concatenate([data["h_x"] for data in payload.values()])
    all_y = np.concatenate([data["h_y"] for data in payload.values()])
    scale = max(np.ptp(all_x), np.ptp(all_y)) * 0.56
    center_x, center_y = (float(all_x.min() + all_x.max()) / 2, float(all_y.min() + all_y.max()) / 2)
    limits = {"x": [center_x - scale, center_x + scale], "y": [center_y - scale, center_y + scale]}
    figure, axes = plt.subplots(1, 3, figsize=(11.7, 4.0), constrained_layout=True, sharex=True, sharey=True)
    norm = plt.Normalize(0, 360)
    cmap = plt.get_cmap("twilight_shifted")
    for axis, (model_id, data) in zip(axes, payload.items()):
        points = np.column_stack((data["h_x"], data["h_y"]))
        collection = LineCollection(np.stack((points[:-1], points[1:]), axis=1), cmap=cmap, norm=norm, linewidth=2.0)
        collection.set_array(data["angle_deg"][:-1])
        axis.add_collection(collection)
        for angle in (0, 90, 180, 270):
            index = int(np.flatnonzero(data["angle_deg"] == angle)[0])
            axis.scatter(data["h_x"][index], data["h_y"][index], s=16, color="black", zorder=3)
        axis.set_title(f"{model_id}\\nSE_tangent = {SPECS[model_id]['se_tangent']:.3e}", fontsize=10)
        axis.set_xlim(limits["x"])
        axis.set_ylim(limits["y"])
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.2)
        axis.set_xlabel(r"$h_x = \mathrm{Re}\,H_{\uparrow\downarrow}$ (eV)")
    axes[0].set_ylabel(r"$h_y = -\mathrm{Im}\,H_{\uparrow\downarrow}$ (eV)")
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.9, pad=0.02)
    colorbar.set_label(r"rotation angle $\theta$ (deg)")
    figure.suptitle("CrI3 onsite trajectory under fixed-magnitude magnetic rotation\nstructure 32_6 | Cr(0) | orbital 11 | 73 angles", fontsize=12)
    figure.savefig(ROOT / "onsite_circle_comparison.png", dpi=240)
    figure.savefig(ROOT / "onsite_circle_comparison.svg")
    (ROOT / "comparison-results.json").write_text(json.dumps({
        "models": {model_id: json.loads((ROOT / model_id / "onsite_circle.json").read_text()) for model_id in SPECS},
        "shared_limits": limits,
        "protocol_records": len(records),
    }, indent=2) + "\n")


def dry_run() -> None:
    verify_inputs()
    for model_id in SPECS:
        completed = subprocess.run([str(DEEPH), "infer", "--dry-run", str(ROOT / model_id / "infer.toml")], text=True, capture_output=True)
        log = ROOT / model_id / "logs/dry-run.log"
        log.write_text(completed.stdout + completed.stderr)
        if completed.returncode:
            raise RuntimeError(f"{model_id}: dry run failed, see {log}")


def submit() -> None:
    dry_run()
    job_ids = {}
    script_path = Path(__file__).resolve()
    for model_id in SPECS:
        work = ROOT / model_id
        script = work / "submit.sh"
        script.write_text(f'''#!/bin/bash
#SBATCH --job-name=xDeepH-circle-{model_id}
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output={work / 'logs/slurm-%j.out'}
#SBATCH --error={work / 'logs/slurm-%j.err'}
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
export MPLBACKEND=Agg
{DEEPH} infer {work / 'infer.toml'}
{PYTHON} {script_path} analyze --model {model_id}
''')
        script.chmod(0o755)
        result = subprocess.run(["sbatch", "--parsable", str(script)], text=True, capture_output=True, check=True)
        job_ids[model_id] = result.stdout.strip()
    controller = ROOT / "collect.sh"
    dependency = ":".join(job_ids.values())
    controller.write_text(f'''#!/bin/bash
#SBATCH --job-name=xDeepH-circle-collect
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output={ROOT / 'collect-%j.out'}
#SBATCH --error={ROOT / 'collect-%j.err'}
set -euo pipefail
export MPLBACKEND=Agg
{PYTHON} {script_path} collect
''')
    controller.chmod(0o755)
    result = subprocess.run(["sbatch", "--parsable", f"--dependency=afterok:{dependency}", str(controller)], text=True, capture_output=True, check=True)
    (ROOT / "jobs.json").write_text(json.dumps({"inference": job_ids, "collect": result.stdout.strip()}, indent=2) + "\n")
    print(json.dumps({"inference": job_ids, "collect": result.stdout.strip()}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "verify-inputs", "dry-run", "submit", "analyze", "collect"))
    parser.add_argument("--model", choices=tuple(SPECS))
    args = parser.parse_args()
    if args.command == "init":
        init()
    elif args.command == "verify-inputs":
        verify_inputs()
    elif args.command == "dry-run":
        dry_run()
    elif args.command == "submit":
        submit()
    elif args.command == "analyze":
        if not args.model:
            parser.error("--model is required for analyze")
        analyze(args.model)
    else:
        collect()


if __name__ == "__main__":
    main()
