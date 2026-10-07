#!/usr/bin/env python3
"""Prepare and plot a fixed-magnitude magnetic-moment onsite circle."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np


FIELDS = (
    "structure_id",
    "lattice",
    "x",
    "pos",
    "edge_index",
    "edge_attr",
    "edge_key",
    "label",
    "shape_mask",
    "mask",
    "magmom",
)
DYNAMIC_GLOBAL_FIELDS = {
    "__num_graphs__.npy",
    "__info__:all_structure_id.npy",
    "__info__:dataset_name.npy",
    "__info__:edge_num_list.npy",
    "__info__:node_num_list.npy",
    "__info__:structure_num.npy",
}
DATASET_NAME = "CrI3-onsite-circle"


def npy_bytes(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def read_npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def to_cartesian(magmom: np.ndarray) -> np.ndarray:
    magnitude = magmom[:, 1].astype(np.float64)
    theta = np.deg2rad(magmom[:, 2].astype(np.float64))
    phi = np.deg2rad(magmom[:, 3].astype(np.float64))
    return np.column_stack(
        (
            magnitude * np.sin(theta) * np.cos(phi),
            magnitude * np.sin(theta) * np.sin(phi),
            magnitude * np.cos(theta),
        )
    )


def from_cartesian(template: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    result = template.copy()
    magnitude = np.linalg.norm(vectors, axis=1)
    valid = magnitude > 1e-12
    theta = np.zeros_like(magnitude)
    phi = np.zeros_like(magnitude)
    theta[valid] = np.rad2deg(np.arccos(np.clip(vectors[valid, 2] / magnitude[valid], -1.0, 1.0)))
    phi[valid] = np.rad2deg(np.arctan2(vectors[valid, 1], vectors[valid, 0]))
    result[:, 1] = magnitude.astype(result.dtype)
    result[:, 2] = theta.astype(result.dtype)
    result[:, 3] = phi.astype(result.dtype)
    return result


def tangent(vector: np.ndarray) -> np.ndarray:
    unit = vector / np.linalg.norm(vector)
    for basis in np.eye(3):
        candidate = basis - np.dot(basis, unit) * unit
        if np.linalg.norm(candidate) > 1e-8:
            return candidate / np.linalg.norm(candidate)
    raise RuntimeError("Could not construct a tangent direction")


def prepare(args: argparse.Namespace) -> None:
    output = args.root
    output.mkdir(parents=True, exist_ok=True)
    inputs = output / "inputs"
    if inputs.exists() and any(inputs.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty inputs directory: {inputs}")
    inputs.mkdir(exist_ok=True)
    source = Path(args.source_cache)
    with zipfile.ZipFile(source) as archive:
        source_index = int(np.flatnonzero(read_npy(archive, "__info__:all_structure_id.npy") == args.structure_id)[0])
        arrays = {field: read_npy(archive, f"{source_index}:{field}.npy") for field in FIELDS}
        base_mom = arrays["magmom"]
        vectors = to_cartesian(base_mom)
        base = vectors[args.target_index].copy()
        radius = float(np.linalg.norm(base))
        radial = base / radius
        tang = tangent(base)
        records = []
        for angle in range(0, 361, args.step):
            radians = np.deg2rad(angle)
            rotated = vectors.copy()
            rotated[args.target_index] = radius * (np.cos(radians) * radial + np.sin(radians) * tang)
            magmom = from_cartesian(base_mom, rotated)
            if getattr(args, "preserve_other_moments", False):
                target_moment = magmom[args.target_index].copy()
                magmom = base_mom.copy()
                if angle not in (0, 360):
                    magmom[args.target_index] = target_moment
            state_id = getattr(args, "state_id_template", "onsite-circle-{angle:03d}").format(angle=angle)
            records.append({"angle_deg": angle, "structure_id": state_id, "magmom": magmom})
        dataset_name = getattr(args, "dataset_name", DATASET_NAME)
        graph_path = inputs / "graph" / f"{dataset_name}.infer-HwithM.memory.npz"
        graph_path.parent.mkdir()
        with zipfile.ZipFile(graph_path, "w", compression=zipfile.ZIP_STORED) as target:
            for info in archive.infolist():
                name = info.filename
                if name.split(":", 1)[0].isdigit() or name in DYNAMIC_GLOBAL_FIELDS:
                    continue
                target.writestr(name, archive.read(name))
            target.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
            target.writestr("__info__:dataset_name.npy", npy_bytes(np.asarray(dataset_name)))
            target.writestr("__info__:node_num_list.npy", npy_bytes(np.asarray([arrays["x"].shape[0]] * len(records), dtype=np.int64)))
            target.writestr("__info__:edge_num_list.npy", npy_bytes(np.asarray([arrays["edge_index"].shape[1]] * len(records), dtype=np.int64)))
            target.writestr("__info__:structure_num.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
            target.writestr("__info__:all_structure_id.npy", npy_bytes(np.asarray([r["structure_id"] for r in records])))
            for index, record in enumerate(records):
                for field in FIELDS:
                    value = np.asarray(record["structure_id"]) if field == "structure_id" else record["magmom"] if field == "magmom" else arrays[field]
                    target.writestr(f"{index}:{field}.npy", npy_bytes(value))
    (output / "manifest.json").write_text(json.dumps({"structure_id": args.structure_id, "target_index": args.target_index, "step_deg": args.step, "model_id": args.model_id, "graph_path": str(graph_path), "records": [{"angle_deg": r["angle_deg"], "structure_id": r["structure_id"]} for r in records]}, indent=2) + "\n")
    print(graph_path)


def config(args: argparse.Namespace) -> None:
    model = Path(args.model_dir)
    text = f'''[system]
note = "CrI3 onsite circle"
device = "gpu*1"
float_type = "fp32"
random_seed = 42
log_level = "info"
jax_memory_preallocate_percent = 75

[data]
inputs_dir = "{args.root / 'inputs'}"
outputs_dir = "{args.root / 'outputs'}"

[data.dft]
data_dir_depth = 0
validation_check = false

[data.graph]
dataset_name = "{DATASET_NAME}"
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
model_dir = "{model}"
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
    (args.root / "infer.toml").write_text(text)
    print(args.root / "infer.toml")


def extract(args: argparse.Namespace) -> None:
    import h5py

    manifest = json.loads((args.root / "manifest.json").read_text())
    cache = Path(manifest["graph_path"])
    with zipfile.ZipFile(cache) as archive:
        edge_index = read_npy(archive, "0:edge_index.npy")
        edge_attr = read_npy(archive, "0:edge_attr.npy")
        edge_mask = read_npy(archive, "0:shape_mask.npy")
    onsite = np.flatnonzero((edge_index[0] == args.target_index) & (edge_index[1] == args.target_index) & (np.abs(edge_attr[:, 0]) < 1e-5))
    if len(onsite) != 1:
        raise RuntimeError(f"Expected one target onsite edge, found {onsite.tolist()}")
    edge = int(onsite[0])
    paths = sorted((args.root / "outputs").rglob("hamiltonian_pred.h5"))
    if not paths:
        raise FileNotFoundError("No hamiltonian_pred.h5 found")
    path = paths[-1]
    rows = []
    with h5py.File(path) as handle:
        boundaries = handle["chunk_boundaries"][:]
        shapes = handle["chunk_shapes"][:]
        entries = handle["entries"]
        start, end = int(boundaries[edge]), int(boundaries[edge + 1])
        block = np.asarray(entries[start:end]).reshape(tuple(shapes[edge]))
        width = block.shape[0]
        diagonal = np.real(np.diag(block))
    # Select two stable, visibly varying diagonal elements across the circle.
    all_blocks = []
    with h5py.File(path) as handle:
        boundaries = handle["chunk_boundaries"][:]
        shapes = handle["chunk_shapes"][:]
        entries = handle["entries"]
        for e in range(len(shapes)):
            if e != edge:
                continue
            start, end = int(boundaries[e]), int(boundaries[e + 1])
            all_blocks.append(np.asarray(entries[start:end]).reshape(tuple(shapes[e])))
    # The inference output is one HDF5 per graph; gather each angle's file.
    files = sorted((args.root / "outputs").rglob("*/hamiltonian_pred.h5"))
    values = []
    for file in files:
        with h5py.File(file) as handle:
            atom_pairs = handle["atom_pairs"][:]
            edge_here = int(np.flatnonzero(np.all(atom_pairs[:, 2:] == np.array([args.target_index, args.target_index]), axis=1))[0])
            start, end = int(handle["chunk_boundaries"][edge_here]), int(handle["chunk_boundaries"][edge_here + 1])
            shape = tuple(handle["chunk_shapes"][edge_here])
            values.append(np.real(np.diag(np.asarray(handle["entries"][start:end]).reshape(shape))))
    matrix = np.asarray(values)
    spread = np.ptp(matrix, axis=0)
    candidates = np.argsort(spread)[::-1]
    chosen = [int(candidates[0]), int(candidates[1])]
    angles = np.asarray([r["angle_deg"] for r in manifest["records"]], dtype=float)
    order = np.argsort(angles)
    csv_path = args.root / "onsite_circle.csv"
    with csv_path.open("w") as out:
        out.write("angle_deg,x,y\n")
        for i in order:
            out.write(f"{angles[i]:.0f},{matrix[i, chosen[0]]:.12g},{matrix[i, chosen[1]]:.12g}\n")
    (args.root / "onsite_circle_meta.json").write_text(json.dumps({"target_index": args.target_index, "onsite_edge": edge, "diagonal_indices": chosen, "diagonal_spread": spread[chosen].tolist(), "source_output": str(path)}, indent=2) + "\n")
    print(csv_path)


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    data = np.genfromtxt(args.root / "onsite_circle.csv", delimiter=",", names=True)
    theta = data["angle_deg"]
    x, y = data["x"], data["y"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    points = ax.scatter(x, y, c=theta, cmap="hsv", s=34, zorder=3)
    ax.plot(x, y, color="0.35", linewidth=1.1, zorder=2)
    for angle in (0, 90, 180, 270):
        idx = int(np.argmin(np.abs(theta - angle)))
        ax.scatter([x[idx]], [y[idx]], color="black", s=24, zorder=4)
        ax.annotate(f"{int(theta[idx])}°", (x[idx], y[idx]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("onsite diagonal element 1 (real)")
    ax.set_ylabel("onsite diagonal element 2 (real)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.22)
    fig.colorbar(points, ax=ax, label="rotation angle θ (deg)")
    fig.savefig(args.root / "onsite_circle.png", dpi=220)
    fig.savefig(args.root / "onsite_circle.svg")
    print(args.root / "onsite_circle.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "config", "extract", "plot"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, default=Path("/share/lws/projects/xdeeph/code/CrI3/graph/CrI3-mag.train-HwithM.memory.npz"))
    parser.add_argument("--structure-id", default="63_10")
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--state-id-template", default="onsite-circle-{angle:03d}")
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--preserve-other-moments", action="store_true")
    parser.add_argument("--model-id", default="basis-gaussian-c6")
    parser.add_argument("--model-dir", default="/share/lws/projects/xdeeph/code/CrI3/runs-v3/basis-gaussian-c6/outputs/2026-09-26_14-10-56/model")
    args = parser.parse_args()
    {"prepare": prepare, "config": config, "extract": extract, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
