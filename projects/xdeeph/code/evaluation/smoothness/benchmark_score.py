#!/usr/bin/env python3
"""Score fixed-magnitude full/local directional benchmark inference outputs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.directional_metric_benchmark import (
    BENCHMARK_PROTOCOL_ID,
    local_smoothness_profile,
    response_curve,
    summary,
    write_benchmark_report,
)
from evaluation.smoothness.score import masked, output_h5, partitions, prediction_index, profile_geometry, unpack


BLOCK_METADATA_FIELDS = ("block_type", "atom_indices", "spin_block", "orbital_pair")


def block_metadata_status(root: Path, run_id: str, manifest: dict[str, object]) -> dict[str, object]:
    """Validate explicit block metadata; never infer it from matrix shape."""
    declared = manifest.get("block_metadata", {})
    sidecar = declared.get("sidecar_path") if isinstance(declared, dict) else None
    if sidecar:
        path = Path(str(sidecar))
        if not path.is_file():
            return {"status": "unavailable", "reason": "declared sidecar is missing"}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            missing = [field for field in BLOCK_METADATA_FIELDS if field not in payload]
            if missing:
                return {"status": "unavailable", "reason": f"sidecar missing fields: {','.join(missing)}"}
            return {"status": "available", "source": str(path)}
        except (OSError, json.JSONDecodeError) as error:
            return {"status": "unavailable", "reason": f"invalid sidecar: {error}"}
    outputs = sorted((root / "jobs" / run_id).rglob("hamiltonian_pred.h5"))
    if not outputs:
        return {"status": "unavailable", "reason": "no packed HDF5 output"}
    with h5py.File(outputs[0], "r") as handle:
        present = [field for field in BLOCK_METADATA_FIELDS if field in handle]
    missing = [field for field in BLOCK_METADATA_FIELDS if field not in present]
    if missing:
        return {"status": "unavailable", "reason": f"packed HDF5 missing explicit fields: {','.join(missing)}"}
    return {"status": "available", "source": str(outputs[0])}


def profile_values(root: Path, run_id: str, manifest: dict, profile: str) -> dict[str, list[dict[str, object]]]:
    data = manifest["profiles"][profile]
    records = data["records"]
    values: dict[str, list[dict[str, object]]] = {}
    predictions = prediction_index(root, run_id, profile)
    with zipfile.ZipFile(data["graph_path"]) as archive:
        for index, record in enumerate(records):
            state_id = str(record["state_id"])
            geometry = profile_geometry(manifest, profile, index, archive)
            edge_index, edge_attr, edge_key, shape_mask, mask = geometry
            value = unpack(output_h5(root, run_id, profile, state_id, predictions), shape_mask, edge_key)
            values.setdefault(str(record["structure_id"]), []).append({"record": record, "value": value,
                "geometry": {"edge_index": edge_index, "edge_attr": edge_attr, "edge_key": edge_key,
                              "shape_mask": shape_mask, "mask": mask}})
    return values


def flatten(value: np.ndarray, geometry: dict[str, np.ndarray], edge_mask: np.ndarray) -> np.ndarray:
    valid = geometry["shape_mask"] & geometry["mask"]
    return masked(value, valid, edge_mask)


def score(material: str, run_id: str, root: Path, *, profiles: dict | None = None) -> dict[str, object]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("protocol_id") != BENCHMARK_PROTOCOL_ID:
        raise RuntimeError("unexpected benchmark protocol")
    if profiles is None:
        profiles = {name: profile_values(root, run_id, manifest, name)
                    for name in ("full_rotation", "local_tangent")}
    full = profiles["full_rotation"]
    local = profiles["local_tangent"]
    rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for structure_id, entries in full.items():
        entries = sorted(entries, key=lambda item: float(item["record"]["angle_deg"]))
        geometry = entries[0]["geometry"]
        masks = partitions(geometry["edge_index"], geometry["edge_attr"], geometry["edge_key"])
        center = entries[0]["value"]
        angles = [float(item["record"]["angle_deg"]) for item in entries]
        for partition in ("full_canonical", "onsite", "hopping"):
            series = [flatten(item["value"], geometry, masks[partition]) for item in entries]
            curve = response_curve(series[0], np.stack(series), angles)
            curves.append({"model_id": run_id, "structure_id": structure_id, "path_id": "full", "partition": partition, "curve": curve})
    for structure_id, entries in local.items():
        geometry = entries[0]["geometry"]
        masks = partitions(geometry["edge_index"], geometry["edge_attr"], geometry["edge_key"])
        by_path: dict[str, list[dict[str, object]]] = {}
        for item in entries:
            by_path.setdefault(str(item["record"]["path_id"]), []).append(item)
        for path_id, path_entries in by_path.items():
            path_entries.sort(key=lambda item: float(item["record"]["angle_deg"]))
            center_entry = next(item for item in path_entries if float(item["record"]["angle_deg"]) == 0.0)
            for partition in ("full_canonical", "onsite", "hopping"):
                center = flatten(center_entry["value"], geometry, masks[partition])
                samples = {float(item["record"]["angle_deg"]): flatten(item["value"], geometry, masks[partition]) for item in path_entries}
                profile = local_smoothness_profile(samples, center)
                if profile.get("status") != "complete":
                    continue
                for scale, value in profile["taylor_residual"].items():
                    interpolation_value = profile["interpolation_error"].get("5.0", profile["interpolation_error"].get("5"))
                    rows.append({"model_id": run_id, "structure_id": structure_id, "path_id": path_id, "partition": partition, "scale_deg": float(scale), "taylor_residual": value, "derivative_consistency": profile["derivative_consistency"][scale], "interpolation_error": interpolation_value})
    response_summary: dict[str, dict[str, object]] = {}
    for partition in ("full_canonical", "onsite", "hopping"):
        amplitudes = [float(value) for item in curves if item["partition"] == partition for value in item["curve"]["amplitude"]]
        response_summary[partition] = {"status": "available", **summary(amplitudes)} if amplitudes else {"status": "unavailable", "reason": "no response curve"}
    analysis_summary = {}
    for metric in ("derivative_consistency", "interpolation_error"):
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        analysis_summary[metric] = {"status": "available", **summary(values)} if values else {"status": "unavailable", "reason": "no local samples"}
    output = {"protocol_id": BENCHMARK_PROTOCOL_ID, "material": material, "run_id": run_id,
              "layers": {"formal": ["validation_mae", "directional_taylor_residual", "response_amplitude"],
                          "analysis": ["full_rotation_curve", "derivative_consistency", "interpolation_error", "onsite_hopping_decomposition"]},
              "response_summary": response_summary, "smoothness_summary": {"taylor_residual": summary([float(row["taylor_residual"]) for row in rows if row.get("taylor_residual") is not None]) if rows else {"status": "unavailable"}},
              "analysis_summary": analysis_summary, "block_metadata": block_metadata_status(root, run_id, manifest),
              "curves": curves, "metrics": rows, "status": "complete"}
    (root / "response-curves.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    write_benchmark_report(root / "report.json", rows, metadata={"material": material, "run_id": run_id})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("run_id")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.material, args.run_id, args.root), indent=2))


if __name__ == "__main__":
    main()
