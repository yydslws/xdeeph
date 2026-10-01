#!/usr/bin/env python3
"""Score one completed directional benchmark inference root."""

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
import numpy as np

from analysis.directional_metric_benchmark import (
    LOCAL_SCALES_DEG,
    derivative_consistency,
    fourier_metrics,
    geometry_metrics,
    local_interpolation_error,
    polynomial_residual,
    response_norms,
    summary,
)


def read_npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def canonical_mask(edge_key: np.ndarray) -> np.ndarray:
    known = {tuple(int(value) for value in row) for row in edge_key}
    result = np.zeros(len(edge_key), dtype=bool)
    for index, row in enumerate(edge_key):
        key = tuple(int(value) for value in row)
        reverse = (-key[0], -key[1], -key[2], key[4], key[3])
        if reverse not in known:
            raise ValueError(f"missing reverse edge for {key}")
        result[index] = key <= reverse
    return result


def graph_geometry(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with zipfile.ZipFile(path) as archive:
        return (read_npy(archive, "0:edge_index.npy"), read_npy(archive, "0:edge_attr.npy"), read_npy(archive, "0:edge_key.npy"), read_npy(archive, "0:shape_mask.npy"))


def partitions(edge_index: np.ndarray, edge_attr: np.ndarray, edge_key: np.ndarray) -> dict[str, np.ndarray]:
    canonical = canonical_mask(edge_key)
    radius = edge_attr[:, 0]
    onsite = canonical & (edge_index[0] == edge_index[1]) & np.isclose(radius, 0.0, atol=1e-5)
    return {"full": canonical, "onsite": onsite, "hopping": canonical & ~onsite}


def unpack(path: Path, edge_key: np.ndarray, shape_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    with h5py.File(path, "r") as handle:
        atom_pairs = handle["atom_pairs"][:]
        entries = handle["entries"][:]
        boundaries = handle["chunk_boundaries"][:]
        shapes = handle["chunk_shapes"][:]
    if not np.array_equal(atom_pairs, edge_key):
        raise ValueError(f"atom_pairs mismatch: {path}")
    width = max(int(np.prod(shape)) for shape in shapes)
    values = np.zeros((len(edge_key), width), dtype=entries.dtype)
    valid = np.zeros((len(edge_key), width), dtype=bool)
    blocks: list[np.ndarray] = []
    for edge, shape in enumerate(shapes):
        start, end = int(boundaries[edge]), int(boundaries[edge + 1])
        flat = entries[start:end]
        size = flat.size
        positions = np.flatnonzero(np.asarray(shape_mask[edge]).reshape(-1))
        if positions.size != size:
            raise ValueError(f"packed size/mask mismatch at edge {edge}: {size} != {positions.size}")
        values[edge, positions] = flat
        blocks.append(np.asarray(flat).reshape(tuple(int(value) for value in shape)))
        valid[edge, positions] = True
    return values, valid, blocks


def diagnostic_block(block: np.ndarray, kind: str) -> np.ndarray:
    """Extract diagnostic matrix levels without using them for final ranking."""
    matrix = np.asarray(block)
    if kind == "spin_block" and matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and matrix.shape[0] % 2 == 0:
        half = matrix.shape[0] // 2
        return np.concatenate((matrix[:half, :half].reshape(-1), matrix[half:, half:].reshape(-1)))
    if kind == "orbital_pair" and matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and matrix.shape[0] % 2 == 0:
        pairs = [matrix[index:index + 2, index:index + 2].reshape(-1) for index in range(0, matrix.shape[0], 2)]
        return np.concatenate(pairs) if pairs else matrix.reshape(-1)
    return matrix.reshape(-1)


def state_output(root: Path, model_id: str, state_id: str) -> Path:
    matches = sorted((root / "jobs" / model_id).rglob("hamiltonian_pred.h5"), key=lambda item: item.stat().st_mtime_ns, reverse=True)
    matches = [path for path in matches if path.parent.name == state_id]
    if not matches:
        raise FileNotFoundError(f"missing output for {model_id}/{state_id}")
    return matches[0]


def state_output_index(root: Path, model_id: str) -> dict[str, Path]:
    """Index inference outputs once; avoid an O(states * files) directory scan."""
    index: dict[str, Path] = {}
    for path in (root / "jobs" / model_id).rglob("hamiltonian_pred.h5"):
        state_id = path.parent.name
        previous = index.get(state_id)
        if previous is None or path.stat().st_mtime_ns > previous.stat().st_mtime_ns:
            index[state_id] = path
    return index


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_model(root: Path, model_id: str, graph_path: Path, records: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    edge_index, edge_attr, edge_key, shape_mask = graph_geometry(graph_path)
    masks = partitions(edge_index, edge_attr, edge_key)
    output_index = state_output_index(root, model_id)
    state_values: dict[str, dict[str, np.ndarray]] = {}
    state_blocks: dict[str, list[np.ndarray]] = {}
    state_valid: dict[str, np.ndarray] = {}
    for record in records:
        state_id = str(record["state_id"])
        try:
            output_path = output_index[state_id]
        except KeyError as exc:
            raise FileNotFoundError(f"missing output for {model_id}/{state_id}") from exc
        values, valid, blocks = unpack(output_path, edge_key, shape_mask)
        state_values[state_id] = values
        state_valid[state_id] = valid
        state_blocks[state_id] = blocks

    def vector(state_id: str, partition: str) -> np.ndarray:
        if partition in {"spin_block", "orbital_pair"}:
            selected = []
            for edge, block in enumerate(state_blocks[state_id]):
                if masks["full"][edge]:
                    selected.append(diagnostic_block(block, partition))
            return np.concatenate(selected) if selected else np.zeros(0, dtype=np.float64)
        edge_mask = masks[partition]
        valid = state_valid[state_id] & edge_mask[:, None]
        return state_values[state_id][valid]

    by_structure: dict[str, list[dict[str, object]]] = {}
    for record in records:
        by_structure.setdefault(str(record["source_structure_id"]), []).append(record)
    raw: list[dict[str, object]] = []
    noise: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    response_scales: list[float] = []
    for structure_id, structure_records in by_structure.items():
        zeros = [row for row in structure_records if row["mode"] == "zero"]
        center_id = str(zeros[0]["state_id"])
        for partition in masks:
            zero_vectors = [vector(str(row["state_id"]), partition) for row in zeros]
            floor = max((float(np.linalg.norm(value - zero_vectors[0])) for value in zero_vectors[1:]), default=0.0)
            noise.append({"model_id": model_id, "structure_id": structure_id, "partition": partition, "noise_floor": floor})
        local = [row for row in structure_records if row["mode"] == "local"]
        for direction in sorted({float(row["direction_deg"]) for row in local}):
            subset = [row for row in local if float(row["direction_deg"]) == direction]
            by_offset = {round(float(row["offset_deg"]), 6): str(row["state_id"]) for row in subset}
            for scale in LOCAL_SCALES_DEG:
                offsets = sorted({round(abs(offset), 6) for offset in by_offset if abs(offset) <= scale + 1e-6})
                if len(offsets) < 2:
                    continue
                steps = np.asarray([-value for value in offsets[::-1]] + offsets, dtype=float)
                for partition in (*masks, "spin_block", "orbital_pair"):
                    if partition not in masks:
                        continue
                    center = vector(center_id, partition)
                    samples = np.stack([vector(by_offset[round(float(step), 6)], partition) for step in steps])
                    for normalization in ("response", "absolute"):
                        value, residual, response = polynomial_residual(center, samples, steps, normalization=normalization)
                        raw.append({"model_id": model_id, "structure_id": structure_id, "metric": "taylor_residual", "normalization": normalization, "scale_deg": scale, "direction_deg": direction, "partition": partition, "value": value, "residual": residual, "response": response})
                    for h in (5.0, 10.0):
                        if h <= scale and h / 2.0 in by_offset:
                            plus_h, minus_h = vector(by_offset[h], partition), vector(by_offset[-h], partition)
                            plus_half, minus_half = vector(by_offset[h / 2.0], partition), vector(by_offset[-h / 2.0], partition)
                            value = derivative_consistency(plus_h, minus_h, plus_half, minus_half, h)
                            raw.append({"model_id": model_id, "structure_id": structure_id, "metric": "derivative_consistency", "normalization": "response", "scale_deg": h, "direction_deg": direction, "partition": partition, "value": value, "residual": value, "response": 1.0})
                    if all(value in by_offset and -value in by_offset for value in (5.0, 10.0, 20.0)):
                        side_ids = [by_offset[-20.0], by_offset[-10.0], by_offset[-5.0], by_offset[5.0], by_offset[10.0], by_offset[20.0]]
                        side = np.stack([vector(state_id, partition) for state_id in side_ids])
                        value, error = local_interpolation_error(center, side, np.asarray([5.0, 10.0, 20.0]))
                        raw.append({"model_id": model_id, "structure_id": structure_id, "metric": "local_interpolation_error", "normalization": "response", "scale_deg": 5.0, "direction_deg": direction, "support_scales_deg": "5,10,20", "partition": partition, "value": value, "residual": error, "response": 1.0})
                    amplitudes = response_norms(center, samples)
                    for step, amplitude in zip(steps.tolist(), amplitudes.tolist()):
                        curves.append({"model_id": model_id, "structure_id": structure_id, "profile": "local_tangent", "direction_deg": direction, "angle_deg": float(step), "partition": partition, "amplitude": float(amplitude), "state_id": by_offset[round(float(step), 6)]})
        full = sorted((row for row in structure_records if row["mode"] == "full"), key=lambda row: int(row["full_index"]))
        closure = [row for row in structure_records if row["mode"] == "full-closure"]
        for partition in masks:
            trajectory = np.stack([vector(str(row["state_id"]), partition) for row in full])
            if closure:
                closure_error = float(np.linalg.norm(vector(str(closure[0]["state_id"]), partition) - trajectory[0]))
                noise.append({"model_id": model_id, "structure_id": structure_id, "partition": partition, "noise_floor": closure_error, "diagnostic": "rotation_closure_error"})
            for metric, value in fourier_metrics(trajectory).items():
                raw.append({"model_id": model_id, "structure_id": structure_id, "metric": metric, "normalization": "none", "scale_deg": 360.0, "direction_deg": 0.0, "partition": partition, "value": value, "residual": value, "response": 1.0})
            for metric, value in geometry_metrics(trajectory).items():
                raw.append({"model_id": model_id, "structure_id": structure_id, "metric": metric, "normalization": "none", "scale_deg": 360.0, "direction_deg": 0.0, "partition": partition, "value": value, "residual": value, "response": 1.0})
            angles = [float(row["full_index"]) * 5.0 for row in full]
            for angle, row, amplitude in zip(angles, full, response_norms(trajectory[0], trajectory)):
                curves.append({"model_id": model_id, "structure_id": structure_id, "profile": "full_rotation", "direction_deg": 0.0, "angle_deg": angle, "partition": partition, "amplitude": float(amplitude), "state_id": str(row["state_id"])})
            if closure:
                closure_vector = vector(str(closure[0]["state_id"]), partition)
                curves.append({"model_id": model_id, "structure_id": structure_id, "profile": "full_rotation", "direction_deg": 0.0, "angle_deg": 360.0, "partition": partition, "amplitude": float(np.linalg.norm(closure_vector - trajectory[0])), "state_id": str(closure[0]["state_id"])})
            response_scales.extend(float(np.linalg.norm(trajectory[index] - trajectory[0])) for index in range(1, len(trajectory)))
    global_scale = float(np.sqrt(np.mean(np.square(response_scales)))) if response_scales else 1.0
    for row in raw:
        if row["metric"] == "taylor_residual" and row["normalization"] == "response":
            row["global_scale"] = global_scale
    return raw, noise, curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    args = parser.parse_args()
    manifest = json.loads((args.root / "benchmark_manifest.json").read_text(encoding="utf-8"))
    raw, noise, curves = score_model(args.root, args.model_id, Path(manifest["graph_path"]), manifest["records"])
    fields = ["model_id", "structure_id", "metric", "normalization", "scale_deg", "direction_deg", "support_scales_deg", "partition", "value", "residual", "response", "global_scale"]
    for row in raw:
        row.setdefault("support_scales_deg", "")
    write_csv(args.root / "models" / args.model_id / "raw_metric_rows.csv", fields, raw)
    noise_fields = sorted({key for row in noise for key in row} | {"model_id", "structure_id", "partition", "noise_floor"})
    write_csv(args.root / "models" / args.model_id / "noise_robustness.csv", noise_fields, noise)
    aggregates: list[dict[str, object]] = []
    groups: dict[tuple[str, str, str, str], list[float]] = {}
    for row in raw:
        key = (str(row["metric"]), str(row["normalization"]), str(row["partition"]), str(row["scale_deg"]))
        groups.setdefault(key, []).append(float(row["value"]))
    for (metric, normalization, partition, scale), values in groups.items():
        aggregates.append({"model_id": args.model_id, "metric": metric, "normalization": normalization, "partition": partition, "scale_deg": scale, **summary(values)})
    write_csv(args.root / "models" / args.model_id / "aggregate_metrics.csv", ["model_id", "metric", "normalization", "partition", "scale_deg", "mean", "median", "p90", "max"], aggregates)
    model_root = args.root / "models" / args.model_id
    (model_root / "response_curves.json").write_text(json.dumps({"model_id": args.model_id, "protocol_id": manifest.get("benchmark_version", ""), "curves": curves}, indent=2) + "\n", encoding="utf-8")
    metadata = manifest.get("block_metadata")
    block_status = metadata if isinstance(metadata, dict) else {"status": "unavailable", "reason": "explicit orbital-pair/spin-block metadata is absent"}
    (model_root / "block_metadata.json").write_text(json.dumps(block_status, indent=2) + "\n", encoding="utf-8")
    (model_root / "status.json").write_text(json.dumps({"model_id": args.model_id, "status": "scored", "raw_rows": len(raw), "noise_rows": len(noise), "aggregate_rows": len(aggregates)}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_id": args.model_id, "raw_rows": len(raw), "noise_rows": len(noise), "aggregate_rows": len(aggregates), "curve_rows": len(curves)}, indent=2))


if __name__ == "__main__":
    main()
