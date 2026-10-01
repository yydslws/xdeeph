#!/usr/bin/env python3
"""Plot radial onsite response from the existing v3 smoothness inference."""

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
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/share/lws/projects/xdeeph/legacy/CrI3/evaluations-v3/magnetic-smoothness")
MODEL = "irreps-wide"
STRUCTURE = "20_7"
TARGET = 0
ORBITAL = 11
SPATIAL_ORBITAL_COUNT = 14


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


def onsite_block(path: Path, target: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        pairs = handle["atom_pairs"][:]
        selected = np.flatnonzero(
            (pairs[:, :3] == 0).all(axis=1)
            & (pairs[:, 3] == target)
            & (pairs[:, 4] == target)
        )
        if len(selected) != 1:
            raise RuntimeError(f"Expected one target onsite edge in {path}, found {selected.tolist()}")
        edge = int(selected[0])
        start = int(handle["chunk_boundaries"][edge])
        end = int(handle["chunk_boundaries"][edge + 1])
        shape = tuple(int(value) for value in handle["chunk_shapes"][edge])
        if shape != (28, 28):
            raise RuntimeError(f"Unexpected target onsite shape {shape} in {path}")
        return np.asarray(handle["entries"][start:end]).reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--structure", default=STRUCTURE)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--orbital", type=int, default=ORBITAL)
    args = parser.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    perturb = manifest["profiles"]["perturbations"]
    radial_records = [
        record
        for record in perturb["records"]
        if record["source_id"] == args.structure and record["direction"] == "radial"
    ]
    zero_records = [
        record
        for record in manifest["profiles"]["zero"]["records"]
        if record["source_id"] == args.structure
    ]
    if len(radial_records) != 6 or not zero_records:
        raise RuntimeError(f"Expected six radial and at least one zero record for {args.structure}")

    perturb_graph_path = Path(str(perturb["graph_path"]).replace("/share/lws/projects/xdeeph/code", "/share/lws/projects/xdeeph/legacy"))
    zero_graph_path = Path(
        str(manifest["profiles"]["zero"]["graph_path"]).replace("/share/lws/projects/xdeeph/code", "/share/lws/projects/xdeeph/legacy")
    )
    magnitude_by_state: dict[str, float] = {}
    for graph_path, records in ((perturb_graph_path, radial_records), (zero_graph_path, [zero_records[0]])):
        with zipfile.ZipFile(graph_path) as archive:
            identifiers = read_npy(archive, "__info__:all_structure_id.npy")
            positions = {str(identifier): index for index, identifier in enumerate(identifiers)}
            for record in records:
                state_id = str(record["state_id"])
                if state_id not in positions:
                    raise RuntimeError(f"State {state_id} is missing from {graph_path}")
                magmom = read_npy(archive, f"{positions[state_id]}:magmom.npy")
                magnitude_by_state[state_id] = float(np.linalg.norm(to_cartesian(magmom)[args.target]))

    perturb_root = args.root / "jobs" / args.model / "perturbations" / "outputs"
    zero_root = args.root / "jobs" / args.model / "zero" / "outputs"
    perturb_files = {path.parent.name: path for path in perturb_root.rglob("hamiltonian_pred.h5")}
    zero_files = {path.parent.name: path for path in zero_root.rglob("hamiltonian_pred.h5")}
    zero_state = str(zero_records[0]["state_id"])
    if zero_state not in zero_files:
        raise FileNotFoundError(f"Missing zero output for {zero_state}")
    baseline = onsite_block(zero_files[zero_state], args.target)
    up, down = args.orbital, args.orbital + SPATIAL_ORBITAL_COUNT
    baseline_h = baseline[up, down]
    baseline_magnitude = magnitude_by_state[zero_state]

    rows: list[dict[str, object]] = [{
        "state_id": zero_state,
        "direction": "zero",
        "sign": 0,
        "step_multiplier": 0.0,
        "delta_magnitude": 0.0,
        "h_x": float(np.real(baseline_h)),
        "h_y": float(-np.imag(baseline_h)),
        "delta_h_x": 0.0,
        "delta_h_y": 0.0,
        "delta_block_frobenius": 0.0,
    }]
    for record in radial_records:
        state_id = str(record["state_id"])
        path = perturb_files.get(state_id)
        if path is None:
            raise FileNotFoundError(f"Missing radial output for {state_id}")
        block = onsite_block(path, args.target)
        h = block[up, down]
        rows.append({
            "state_id": state_id,
            "direction": "radial",
            "sign": int(record["sign"]),
            "step_multiplier": float(record["step_multiplier"]),
            "delta_magnitude": magnitude_by_state[state_id] - baseline_magnitude,
            "h_x": float(np.real(h)),
            "h_y": float(-np.imag(h)),
            "delta_h_x": float(np.real(h - baseline_h)),
            "delta_h_y": float(-np.imag(h - baseline_h)),
            "delta_block_frobenius": float(np.linalg.norm(block - baseline)),
        })
    rows.sort(key=lambda row: float(row["delta_magnitude"]))

    csv_path = args.root / f"radial_onsite_response_{args.model}_{args.structure}.csv"
    fields = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "model_id": args.model,
        "structure_id": args.structure,
        "target_cr_index": args.target,
        "orbital_index": args.orbital,
        "spin_block_indices": [up, down],
        "point_count": len(rows),
        "radial_point_count": len(radial_records),
        "baseline_magnitude": baseline_magnitude,
        "coordinates": {"x": "|m|-|m0|", "left_y": "delta h_x, delta h_y", "right_y": "Frobenius norm of onsite block difference"},
        "interpretation": "radial response diagnostic; deviations from a straight local trend indicate nonlinearity",
    }
    json_path = args.root / f"radial_onsite_response_{args.model}_{args.structure}.json"
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    x = np.asarray([row["delta_magnitude"] for row in rows], dtype=float)
    delta_hx = np.asarray([row["delta_h_x"] for row in rows], dtype=float)
    delta_hy = np.asarray([row["delta_h_y"] for row in rows], dtype=float)
    frobenius = np.asarray([row["delta_block_frobenius"] for row in rows], dtype=float)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    axes[0].axhline(0, color="#777777", linewidth=0.8, alpha=0.6)
    axes[0].axvline(0, color="#777777", linewidth=0.8, alpha=0.6)
    axes[0].plot(x, delta_hx, "o-", color="#0072B2", linewidth=1.8, markersize=5, label=r"$\Delta h_x$")
    axes[0].plot(x, delta_hy, "s-", color="#D55E00", linewidth=1.8, markersize=5, label=r"$\Delta h_y$")
    axes[0].set_xlabel(r"$|m|-|m_0|$ ($\mu_B$)")
    axes[0].set_ylabel("onsite spin response change (eV)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.22)
    axes[0].set_title("spin onsite components")
    axes[1].axvline(0, color="#777777", linewidth=0.8, alpha=0.6)
    axes[1].plot(x, frobenius, "o-", color="#009E73", linewidth=1.8, markersize=5)
    axes[1].set_xlabel(r"$|m|-|m_0|$ ($\mu_B$)")
    axes[1].set_ylabel(r"$\|H_{\mathrm{onsite}}-H_{\mathrm{onsite},0}\|_F$ (eV)")
    axes[1].grid(alpha=0.22)
    axes[1].set_title("full onsite block residual")
    figure.suptitle(f"CrI3 | structure {args.structure} | Cr({args.target}) | orbital {args.orbital}\nradial onsite response")
    figure.savefig(args.root / f"radial_onsite_response_{args.model}_{args.structure}.png", dpi=300)
    figure.savefig(args.root / f"radial_onsite_response_{args.model}_{args.structure}.svg")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
