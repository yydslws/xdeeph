#!/usr/bin/env python3
"""Compute per-structure radial-response amplitudes from existing HDF5 outputs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ROOT = Path("/share/lws/projects/xdeeph/results/NiBr2/evaluations-v3/magnetic-smoothness-20260929-tangent-5-10-20")
DEFAULT_MODELS = ("basis-gaussian-n96-long", "basis-gaussian-n192-long", "wide-lr-2p5e-4-long")
DEFAULT_REFERENCE = "wide-irreps-long"


def npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def graph_geometry(manifest: dict, profile: str, index: int) -> tuple[np.ndarray, ...]:
    path = Path(manifest["profiles"][profile]["graph_path"])
    with zipfile.ZipFile(path) as archive:
        return tuple(npy(archive, f"{index}:{name}.npy") for name in ("edge_index", "edge_attr", "edge_key", "shape_mask", "mask"))


def canonical_mask(edge_key: np.ndarray) -> np.ndarray:
    keys = [tuple(int(value) for value in row) for row in edge_key]
    known = set(keys)
    selected = np.zeros(len(keys), dtype=bool)
    for index, key in enumerate(keys):
        reverse = (-key[0], -key[1], -key[2], key[4], key[3])
        if reverse not in known:
            raise RuntimeError(f"Missing reverse edge for {key}")
        selected[index] = key <= reverse
    return selected


def unpack(path: Path, shape_mask: np.ndarray, expected_edge_key: np.ndarray) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        atom_pairs = handle["atom_pairs"][:]
        entries = handle["entries"][:]
        boundaries = handle["chunk_boundaries"][:]
        chunk_shapes = handle["chunk_shapes"][:]
    if not np.array_equal(atom_pairs, expected_edge_key):
        raise RuntimeError(f"Hamiltonian edge order mismatch: {path}")
    padded = np.zeros(shape_mask.shape, dtype=entries.dtype)
    for edge in range(len(expected_edge_key)):
        start, end = int(boundaries[edge]), int(boundaries[edge + 1])
        positions = np.flatnonzero(shape_mask[edge])
        if end - start != int(np.prod(chunk_shapes[edge])) or len(positions) != end - start:
            raise RuntimeError(f"Packed block shape mismatch at edge {edge}: {path}")
        padded[edge, positions] = entries[start:end]
    return padded


def output_h5(root: Path, run_id: str, profile: str, state_id: str) -> Path:
    matches = [path for path in (root / "jobs" / run_id / profile / "outputs").rglob("hamiltonian_pred.h5") if path.parent.name == state_id]
    if not matches:
        raise FileNotFoundError(f"Missing HDF5 output for {run_id}/{profile}/{state_id}")
    return sorted(matches, key=lambda path: path.stat().st_mtime_ns)[-1]


def radial_amplitudes(root: Path, manifest: dict, run_id: str) -> dict[str, float]:
    zero_records = manifest["profiles"]["zero"]["records"]
    perturb_records = manifest["profiles"]["perturbations"]["records"]
    results: dict[str, float] = {}
    for source in manifest["structures"]:
        structure_id = str(source["structure_id"])
        zero_indices = [i for i, row in enumerate(zero_records) if str(row["source_id"]) == structure_id]
        perturb_indices = [i for i, row in enumerate(perturb_records) if str(row["source_id"]) == structure_id and row["direction"] == "radial"]
        if len(zero_indices) != 3 or len(perturb_indices) != 6:
            raise RuntimeError(f"Expected 3 zero and 6 radial records for {structure_id}")
        _, _, edge_key, shape_mask, mask = graph_geometry(manifest, "perturbations", perturb_indices[0])
        valid = shape_mask & mask
        selected = canonical_mask(edge_key)
        center_geometry = graph_geometry(manifest, "zero", zero_indices[0])
        if not np.array_equal(center_geometry[2], edge_key):
            raise RuntimeError(f"Zero/perturbation geometry mismatch for {structure_id}")
        center = unpack(output_h5(root, run_id, "zero", str(zero_records[zero_indices[0]]["state_id"])), center_geometry[3], edge_key)
        norms: list[float] = []
        for index in perturb_indices:
            value = unpack(output_h5(root, run_id, "perturbations", str(perturb_records[index]["state_id"])), shape_mask, edge_key)
            difference = (value - center)[selected][valid[selected]]
            norms.append(float(np.sqrt(np.sum(np.abs(difference) ** 2, dtype=np.float64))))
        results[structure_id] = float(np.sqrt(np.sum(np.square(norms), dtype=np.float64)))
    return results


def write_outputs(output_dir: Path, values: dict[str, dict[str, float]], reference: str, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_values = values[reference]
    rows = []
    for model_id, model_values in values.items():
        for structure_id, amplitude in model_values.items():
            ref = reference_values[structure_id]
            rows.append({
                "model_id": model_id,
                "structure_id": structure_id,
                "A_radial": f"{amplitude:.9e}",
                "reference_model": reference,
                "reference_A_radial": f"{ref:.9e}",
                "ratio_to_reference": f"{amplitude / ref:.9e}" if ref else "inf",
            })
    with (output_dir / f"{name}_radial_response_by_structure.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for model_id, model_values in values.items():
        amplitudes = np.asarray(list(model_values.values()), dtype=np.float64)
        ratios = amplitudes / np.asarray([reference_values[key] for key in model_values], dtype=np.float64)
        summary_rows.append({
            "model_id": model_id,
            "reference_model": reference,
            "structure_count": len(amplitudes),
            "mean_A_radial": f"{np.mean(amplitudes):.9e}",
            "median_A_radial": f"{np.median(amplitudes):.9e}",
            "max_A_radial": f"{np.max(amplitudes):.9e}",
            "mean_ratio_to_reference": f"{np.mean(ratios):.9e}",
            "median_ratio_to_reference": f"{np.median(ratios):.9e}",
        })
    with (output_dir / f"{name}_radial_response_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    structures = sorted(reference_values)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, (model_id, model_values) in enumerate(values.items()):
        series = [model_values[structure] for structure in structures]
        axes[0].plot(structures, series, marker="o", linewidth=1.8, label=model_id, color=colors(index))
        axes[1].plot(structures, [value / reference_values[structure] for structure, value in zip(structures, series)], marker="o", linewidth=1.8, label=model_id, color=colors(index))
    axes[0].set_ylabel(r"$A_{\rm radial}$")
    axes[1].set_ylabel("ratio to reference")
    for axis in axes:
        axis.set_xlabel("structure id")
        axis.grid(alpha=0.25)
        axis.tick_params(axis="x", rotation=45)
        axis.legend(fontsize=8)
    axes[0].set_title("NiBr2 radial response by structure")
    axes[1].set_title(f"Relative to {reference}")
    figure.savefig(output_dir / f"{name}_radial_response_comparison.png", dpi=220)
    figure.savefig(output_dir / f"{name}_radial_response_comparison.svg")
    plt.close(figure)

    (output_dir / "manifest.json").write_text(json.dumps({"reference_model": reference, "models": list(values), "formula": "sqrt(sum_s ||H(s)-H(0)||_F^2)"}, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--name", default="nibr2")
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    model_ids = list(dict.fromkeys([*args.models, args.reference]))
    values = {model_id: radial_amplitudes(args.root, manifest, model_id) for model_id in model_ids}
    output = args.output or args.root / "analysis" / "radial-response-collapse"
    write_outputs(output, values, args.reference, args.name)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
