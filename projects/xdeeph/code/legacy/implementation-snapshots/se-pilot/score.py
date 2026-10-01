#!/home/lws/software/env/DeepH-pack-v2/bin/python
"""Score the fixed-structure legacy CrI3 Smoothness Error pilot."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path("/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot")
EPSILON = 1e-12
SNR_RELIABLE_MIN = 10.0
PARTITIONS = ("full_canonical", "onsite", "nearest_neighbor")
RESULT_FIELDS = ["model_id", "val_mae", "budget", "se_full", "se_onsite", "se_nearest", "unreliable_points", "total_points", "status"]
DETAIL_FIELDS = ["model_id", "structure_id", "direction", "partition", "se", "signal", "noise_floor", "snr", "reliable"]
NOISE_FIELDS = ["model_id", "structure_id", "partition", "noise_floor"]


def npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def frobenius(value: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.abs(value) ** 2, dtype=np.float64)))


def derivative_noise_floor(values: list[np.ndarray], step: float) -> float:
    return float(np.median([frobenius(right - left) / (2.0 * step) for left, right in combinations(values, 2)]))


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


def partition_masks(edge_index: np.ndarray, edge_attr: np.ndarray, edge_key: np.ndarray) -> dict[str, np.ndarray]:
    canonical = canonical_mask(edge_key)
    radius = edge_attr[:, 0]
    onsite = canonical & (edge_index[0] == edge_index[1]) & np.isclose(radius, 0.0, atol=1e-5)
    positive = radius[radius > 1e-5]
    if not len(positive):
        raise RuntimeError("No non-onsite edges exist")
    nearest = canonical & np.isclose(radius, np.min(positive), atol=1e-5, rtol=0.0)
    return {"full_canonical": canonical, "onsite": onsite, "nearest_neighbor": nearest}


def output_h5(model_id: str, profile: str, state_id: str) -> Path:
    root = ROOT / "models" / model_id / profile / "outputs"
    matches = [path for path in root.rglob("hamiltonian_pred.h5") if path.parent.name == state_id]
    if not matches:
        raise FileNotFoundError(f"Missing HDF5 for {model_id}/{profile}/{state_id}")
    return max(matches, key=lambda path: path.stat().st_mtime_ns)


def unpack(path: Path, shape_mask: np.ndarray, edge_key: np.ndarray) -> np.ndarray:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("h5py is required to read packed DeepH outputs") from error
    with h5py.File(path, "r") as handle:
        required = {"atom_pairs", "entries", "chunk_boundaries", "chunk_shapes"}
        if not required.issubset(handle):
            raise RuntimeError(f"Not a packed HDF5 output: {path}")
        atom_pairs, entries = handle["atom_pairs"][:], handle["entries"][:]
        boundaries, shapes = handle["chunk_boundaries"][:], handle["chunk_shapes"][:]
    if not np.array_equal(atom_pairs, edge_key):
        raise RuntimeError(f"atom_pairs != edge_key: {path}")
    if len(boundaries) != len(edge_key) + 1 or len(shapes) != len(edge_key) or int(boundaries[-1]) != len(entries):
        raise RuntimeError(f"Packed HDF5 layout mismatch: {path}")
    result = np.zeros(shape_mask.shape, dtype=entries.dtype)
    for edge in range(len(edge_key)):
        start, end = int(boundaries[edge]), int(boundaries[edge + 1])
        positions = np.flatnonzero(shape_mask[edge])
        if end - start != int(np.prod(shapes[edge])) or len(positions) != end - start:
            raise RuntimeError(f"Packed HDF5 block mismatch for edge {edge}: {path}")
        result[edge, positions] = entries[start:end]
    return result


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(temporary).replace(path)


def geometry(manifest: dict, profile: str, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = manifest["profiles"][profile]["states"][index]
    with zipfile.ZipFile(state["cache_path"]) as archive:
        return tuple(npy(archive, f"{index}:{field}.npy") for field in ("edge_index", "edge_attr", "edge_key", "shape_mask", "mask"))  # type: ignore[return-value]


def selected(value: np.ndarray, valid: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return value[edges][valid[edges]]


def grouped_states(records: list[dict]) -> dict[tuple[str, float], dict[int, dict]]:
    groups: dict[tuple[str, float], dict[int, dict]] = {}
    for record in records:
        if record["role"] != "perturbation":
            continue
        groups.setdefault((str(record["direction"]), float(record["requested_relative_step"])), {})[int(record["sign"])] = record
    if len(groups) != 6 or any(set(pair) != {-1, 1} for pair in groups.values()):
        raise RuntimeError("Pilot perturbation states are incomplete")
    return groups


def load_manifest() -> dict:
    return json.loads((ROOT / "batch_manifest.json").read_text(encoding="utf-8"))


def zero_rows(manifest: dict) -> list[dict[str, object]]:
    states = manifest["profiles"]["zero_repeat"]["states"]
    if len(states) != 3:
        raise RuntimeError("Expected three zero perturbation repeats")
    edge_index, edge_attr, edge_key, shape_mask, mask = geometry(manifest, "zero_repeat", 0)
    valid = shape_mask & mask
    masks = partition_masks(edge_index, edge_attr, edge_key)
    reference = next(state for state in manifest["profiles"]["screen"]["states"] if state["name"] == "local_radial_relative_0.010_plus")
    step = float(reference["effective_absolute_step"])
    rows: list[dict[str, object]] = []
    for model_id in manifest["models"]:
        predictions = [unpack(output_h5(model_id, "zero", str(state["batch_structure_id"])), shape_mask, edge_key) for state in states]
        for partition, edges in masks.items():
            floor = derivative_noise_floor([selected(value, valid, edges) for value in predictions], step)
            rows.append({"model_id": model_id, "structure_id": "32_6", "partition": partition, "noise_floor": f"{floor:.9e}"})
    return rows


def calculate(manifest: dict) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    zero_states = manifest["profiles"]["zero_repeat"]["states"]
    perturb_states = manifest["profiles"]["screen"]["states"]
    groups = grouped_states(perturb_states)
    edge_index, edge_attr, edge_key, shape_mask, mask = geometry(manifest, "screen", 0)
    zero_geometry = geometry(manifest, "zero_repeat", 0)
    if not np.array_equal(edge_key, zero_geometry[2]):
        raise RuntimeError("Zero and perturbation input graphs differ")
    valid = shape_mask & mask
    masks = partition_masks(edge_index, edge_attr, edge_key)
    reference = groups[("radial", 0.01)][1]
    noise_step = float(reference["effective_absolute_step"])
    details: list[dict[str, object]] = []
    noise_rows: list[dict[str, object]] = []
    results: list[dict[str, object]] = []
    for model_id, metadata in manifest["models"].items():
        zero_predictions = [unpack(output_h5(model_id, "zero", str(state["batch_structure_id"])), zero_geometry[3], zero_geometry[2]) for state in zero_states]
        scores = {partition: [] for partition in PARTITIONS}
        unreliable = 0
        for partition, edges in masks.items():
            floor = derivative_noise_floor([selected(value, valid, edges) for value in zero_predictions], noise_step)
            noise_rows.append({"model_id": model_id, "structure_id": "32_6", "partition": partition, "noise_floor": f"{floor:.9e}"})
            for direction in ("radial", "tangent_1", "tangent_2"):
                derivatives = []
                for relative in (0.01, 0.05):
                    pair = groups[(direction, relative)]
                    plus = unpack(output_h5(model_id, "perturb", str(pair[1]["batch_structure_id"])), shape_mask, edge_key)
                    minus = unpack(output_h5(model_id, "perturb", str(pair[-1]["batch_structure_id"])), shape_mask, edge_key)
                    h = 0.5 * (float(pair[1]["effective_absolute_step"]) + float(pair[-1]["effective_absolute_step"]))
                    derivatives.append((selected(plus, valid, edges) - selected(minus, valid, edges)) / (2.0 * h))
                signal = 0.5 * (frobenius(derivatives[0]) + frobenius(derivatives[1]))
                se = frobenius(derivatives[0] - derivatives[1]) / (signal + EPSILON)
                snr = float("inf") if floor <= EPSILON and signal > EPSILON else (0.0 if floor <= EPSILON else signal / floor)
                reliable = snr >= SNR_RELIABLE_MIN
                details.append({"model_id": model_id, "structure_id": "32_6", "direction": direction, "partition": partition, "se": f"{se:.9e}", "signal": f"{signal:.9e}", "noise_floor": f"{floor:.9e}", "snr": f"{snr:.9e}" if np.isfinite(snr) else "inf", "reliable": str(reliable).lower()})
                scores[partition].append(se)
                if partition == "full_canonical" and not reliable:
                    unreliable += 1
        results.append({"model_id": model_id, "val_mae": f"{float(metadata['val_mae']):.9e}", "budget": str(metadata["budget"]), "se_full": f"{np.mean(scores['full_canonical']):.9e}", "se_onsite": f"{np.mean(scores['onsite']):.9e}", "se_nearest": f"{np.mean(scores['nearest_neighbor']):.9e}", "unreliable_points": str(unreliable), "total_points": "3", "status": "done"})
    return results, details, noise_rows


def decision(results: list[dict[str, object]]) -> dict[str, object]:
    best = min(float(row["val_mae"]) for row in results)
    passing = [row for row in results if float(row["val_mae"]) <= 1.05 * best]
    comparisons = []
    for left, right in combinations(passing, 2):
        left_se, right_se = float(left["se_full"]), float(right["se_full"])
        relative = abs(left_se - right_se) / max(min(left_se, right_se), EPSILON)
        comparisons.append({"models": [left["model_id"], right["model_id"]], "relative_se_difference": relative, "passes_20_percent": relative >= 0.20})
    expand = any(item["passes_20_percent"] for item in comparisons)
    return {"structure_id": "32_6", "best_val_mae": best, "accuracy_gate": 0.05, "passing_models": [row["model_id"] for row in passing], "comparisons": comparisons, "expand_to_four_structures": expand, "recommendation": "expand" if expand else "do_not_expand"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-only", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.zero_only == args.score:
        parser.error("Choose exactly one of --zero-only or --score")
    manifest = load_manifest()
    if args.zero_only:
        atomic_csv(ROOT / "noise-floor.csv", NOISE_FIELDS, zero_rows(manifest))
        return
    results, details, noise_rows = calculate(manifest)
    atomic_csv(ROOT / "se-results.csv", RESULT_FIELDS, results)
    atomic_csv(ROOT / "se-detail.csv", DETAIL_FIELDS, details)
    atomic_csv(ROOT / "noise-floor.csv", NOISE_FIELDS, noise_rows)
    (ROOT / "decision.json").write_text(json.dumps(decision(results), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
