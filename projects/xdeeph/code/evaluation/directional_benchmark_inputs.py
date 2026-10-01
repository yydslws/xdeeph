#!/usr/bin/env python3
"""Build isolated fixed-magnitude directional benchmark graph caches.

The source cache is read-only.  This writer creates a new memory graph archive
under the benchmark root and records every generated state in the manifest.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np


FIELDS = (
    "structure_id", "lattice", "x", "pos", "edge_index", "edge_attr", "edge_key",
    "label", "shape_mask", "mask", "magmom", "overlap",
)
LOCAL_OFFSETS_DEG = (0.625, 1.25, 1.875, 2.5, 3.75, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0)
TANGENT_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)
FULL_ROTATION_DEG = tuple(float(value) for value in range(0, 360, 5))


def npy_bytes(value: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=False)
    return stream.getvalue()


def read_npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def to_cartesian(magmom: np.ndarray) -> np.ndarray:
    magnitude = magmom[:, 1].astype(np.float64)
    theta = np.deg2rad(magmom[:, 2].astype(np.float64))
    phi = np.deg2rad(magmom[:, 3].astype(np.float64))
    return np.column_stack((
        magnitude * np.sin(theta) * np.cos(phi),
        magnitude * np.sin(theta) * np.sin(phi),
        magnitude * np.cos(theta),
    ))


def from_cartesian(template: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    result = template.copy()
    magnitude = np.linalg.norm(vectors, axis=1)
    active = magnitude > 1e-12
    theta = np.zeros_like(magnitude)
    phi = np.zeros_like(magnitude)
    theta[active] = np.rad2deg(np.arccos(np.clip(vectors[active, 2] / magnitude[active], -1.0, 1.0)))
    phi[active] = np.rad2deg(np.arctan2(vectors[active, 1], vectors[active, 0]))
    result[:, 1] = magnitude.astype(result.dtype)
    result[:, 2] = theta.astype(result.dtype)
    result[:, 3] = phi.astype(result.dtype)
    return result


def tangent_basis(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = np.linalg.norm(vector)
    radial = vector / radius
    for axis in np.eye(3):
        candidate = axis - np.dot(axis, radial) * radial
        if np.linalg.norm(candidate) > 1e-8:
            tangent_1 = candidate / np.linalg.norm(candidate)
            tangent_2 = np.cross(radial, tangent_1)
            return radial, tangent_1, tangent_2
    raise RuntimeError("could not construct tangent basis")


def rotate_in_plane(base: np.ndarray, tangent: np.ndarray, angle_deg: float) -> np.ndarray:
    radius = float(np.linalg.norm(base))
    radial = base / radius
    angle = np.deg2rad(angle_deg)
    return radius * (np.cos(angle) * radial + np.sin(angle) * tangent)


def graph_type(material: str) -> str:
    return "HSwithM" if material == "NiBr2" else "HwithM"


def choose_sources(archive: zipfile.ZipFile, requested: list[str] | None) -> list[tuple[str, int, int]]:
    identifiers = [str(value) for value in read_npy(archive, "__info__:all_structure_id.npy")]
    candidates: dict[str, tuple[int, int, float]] = {}
    for index, identifier in enumerate(identifiers):
        source_id = identifier.split("__", 1)[0]
        if source_id in candidates or "__zero-a" not in identifier:
            continue
        magmom = read_npy(archive, f"{index}:magmom.npy")
        magnetic = np.flatnonzero((magmom[:, 0] == 1) & (magmom[:, 1] > 1e-12))
        if magnetic.size:
            candidates[source_id] = (index, int(magnetic[0]), float(magmom[magnetic[0], 1]))
    if requested:
        missing = [item for item in requested if item not in candidates]
        if missing:
            raise ValueError(f"requested structures are absent from source cache: {missing}")
        selected = requested
    else:
        ordered = sorted(candidates, key=lambda item: (candidates[item][2], item))
        if len(ordered) < 4:
            raise ValueError(f"need at least four magnetic structures, found {len(ordered)}")
        selected = [ordered[index] for index in np.linspace(0, len(ordered) - 1, 4).round().astype(int)]
    return [(source_id, candidates[source_id][0], candidates[source_id][1]) for source_id in selected]


def build(args: argparse.Namespace) -> None:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty benchmark root: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    graph_path = args.output / "inputs" / "graph" / f"{args.material}-directional-benchmark.infer-{graph_type(args.material)}.memory.npz"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    static_payloads: list[dict[str, bytes]] = []
    source_records: list[dict[str, object]] = []

    with zipfile.ZipFile(args.source_cache) as source:
        selected = choose_sources(source, args.structure_ids)
        for structure_id, source_index, target_index in selected:
            arrays = {field: read_npy(source, f"{source_index}:{field}.npy") for field in FIELDS if f"{source_index}:{field}.npy" in source.namelist()}
            base_magmom = arrays["magmom"]
            vectors = to_cartesian(base_magmom)
            base = vectors[target_index].copy()
            radial, tangent_1, tangent_2 = tangent_basis(base)
            static = {field: source.read(f"{source_index}:{field}.npy") for field in arrays if field not in {"structure_id", "magmom"}}
            source_records.append({"structure_id": structure_id, "source_index": source_index, "target_index": target_index, "moment_magnitude": float(np.linalg.norm(base)), "radial": radial.tolist(), "tangent_1": tangent_1.tolist(), "tangent_2": tangent_2.tolist()})

            def add_state(state_id: str, magmom: np.ndarray, mode: str, direction_deg: float | None = None, offset_deg: float | None = None, full_index: int | None = None) -> None:
                records.append({"state_id": state_id, "source_structure_id": structure_id, "mode": mode, "direction_deg": direction_deg, "offset_deg": offset_deg, "full_index": full_index})
                static_payloads.append(static.copy())
                records[-1]["magmom"] = magmom

            for replicate in ("a", "b", "c"):
                add_state(f"{structure_id}__zero-{replicate}", base_magmom.copy(), "zero")
            for direction_deg in TANGENT_ANGLES_DEG:
                radians = np.deg2rad(direction_deg)
                tangent = np.cos(radians) * tangent_1 + np.sin(radians) * tangent_2
                for offset_deg in LOCAL_OFFSETS_DEG:
                    for sign in (-1.0, 1.0):
                        changed = vectors.copy()
                        changed[target_index] = rotate_in_plane(base, tangent, sign * offset_deg)
                        add_state(f"{structure_id}__local-{int(direction_deg):03d}-{sign:+.0f}-{offset_deg:g}", from_cartesian(base_magmom, changed), "local", direction_deg, sign * offset_deg)
            for full_index, angle_deg in enumerate(FULL_ROTATION_DEG):
                changed = vectors.copy()
                changed[target_index] = rotate_in_plane(base, tangent_1, angle_deg)
                add_state(f"{structure_id}__full-{full_index:03d}", from_cartesian(base_magmom, changed), "full", 0.0, angle_deg, full_index)
            changed = vectors.copy()
            changed[target_index] = rotate_in_plane(base, tangent_1, 360.0)
            add_state(f"{structure_id}__full-closure", from_cartesian(base_magmom, changed), "full-closure", 0.0, 360.0, len(FULL_ROTATION_DEG))

        with zipfile.ZipFile(graph_path, "w", compression=zipfile.ZIP_STORED) as target:
            dynamic = {"__num_graphs__.npy", "__info__:node_num_list.npy", "__info__:edge_num_list.npy", "__info__:structure_num.npy", "__info__:all_structure_id.npy"}
            source_index = selected[0][1]
            for info in source.infolist():
                name = info.filename
                if name.split(":", 1)[0].isdigit() or name in dynamic:
                    continue
                target.writestr(name, source.read(name))
            target.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
            target.writestr("__info__:node_num_list.npy", npy_bytes(np.asarray([read_npy(source, f"{source_index}:x.npy").shape[0]] * len(records), dtype=np.int64)))
            target.writestr("__info__:edge_num_list.npy", npy_bytes(np.asarray([read_npy(source, f"{source_index}:edge_index.npy").shape[1]] * len(records), dtype=np.int64)))
            target.writestr("__info__:structure_num.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
            target.writestr("__info__:all_structure_id.npy", npy_bytes(np.asarray([record["state_id"] for record in records])))
            for index, (record, static) in enumerate(zip(records, static_payloads)):
                target.writestr(f"{index}:structure_id.npy", npy_bytes(np.asarray(record["state_id"])))
                target.writestr(f"{index}:magmom.npy", npy_bytes(record["magmom"]))
                for field, payload in static.items():
                    target.writestr(f"{index}:{field}.npy", payload)

    manifest = {
        "benchmark_version": "directional-metric-benchmark-v1",
        "material": args.material,
        "graph_type": graph_type(args.material),
        "source_cache": str(args.source_cache),
        "graph_path": str(graph_path),
        "structures": source_records,
        "local_offsets_deg": list(LOCAL_OFFSETS_DEG),
        "tangent_angles_deg": list(TANGENT_ANGLES_DEG),
        "full_rotation_deg": list(FULL_ROTATION_DEG),
        "state_count": len(records),
        "records": [{key: value for key, value in record.items() if key != "magmom"} for record in records],
    }
    (args.output / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "state_status.json").write_text(json.dumps({"status": "prepared", "completed_models": [], "failed_models": []}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"graph_path": str(graph_path), "state_count": len(records), "structures": [row["structure_id"] for row in source_records]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--structure-ids", nargs="*")
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
