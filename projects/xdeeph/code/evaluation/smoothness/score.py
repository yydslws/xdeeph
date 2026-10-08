#!/share/lws/environments/deeph/bin/python
"""Score formal directional Taylor residual and separate auxiliary responses."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import gc
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

import h5py
import numpy as np

from evaluation.smoothness.metrics import (
    EPSILON,
    frobenius,
    magnetic_response_gain_from_norms,
    mean_se,
    signal_to_noise,
    taylor_residual,
)
from evaluation.smoothness.ranking import MAIN_METRIC


from common.paths import project_root, run_directory, input_path

ROOT = Path(os.environ.get("XDEEPH_DATA_ROOT", str(project_root() / "runs")))
SHARE_ROOT = Path(os.environ.get("XDEEPH_RESULTS_ROOT", str(project_root() / "runs")))
METRIC_VERSION = "se-taylor-v1"
PARTITIONS = ("full_canonical", "onsite", "hopping", "nearest_neighbor")
RESULT_FIELDS = [
    "model_id", "backbone_run", "basis_type", "basis_num", "budget", "val_mae",
    "best_val_mae", "accuracy_gate", "runtime_id", "se_full", "se_onsite",
    "se_nearest", "se_radial", "se_tangent", "unreliable_points",
    "unreliable_directional_points", "unreliable_radial_points",
    "directional_snr_median", "directional_snr_min", "radial_snr_median", "radial_snr_min",
    "response_full", "response_onsite", "response_hopping", "response_details_path",
    "metric_version", "s_radial", "total_points", "status",
]
DETAIL_FIELDS = [
    "model_id", "structure_id", "direction", "partition", "se", "residual_norm",
    "response_norm", "zero_noise_norm", "snr", "reliable",
]
ZERO_FIELDS = ["model_id", "structure_id", "partition", "max_abs_difference", "relative_difference"]


def npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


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


def partitions(edge_index: np.ndarray, edge_attr: np.ndarray, edge_key: np.ndarray, tolerance: float = 1e-5) -> dict[str, np.ndarray]:
    canonical = canonical_mask(edge_key)
    radius = edge_attr[:, 0]
    onsite = canonical & (edge_index[0] == edge_index[1]) & (np.abs(radius) <= tolerance)
    positive = radius[radius > tolerance]
    if not len(positive):
        raise RuntimeError("Cannot determine nearest-neighbor edge radius")
    nearest_radius = float(np.min(positive))
    nearest = canonical & np.isclose(radius, nearest_radius, atol=tolerance, rtol=0.0)
    return {"full_canonical": canonical, "onsite": onsite, "hopping": canonical & ~onsite,
            "nearest_neighbor": nearest}


def unpack(path: Path, shape_mask: np.ndarray, expected_edge_key: np.ndarray,
           *, check_hermitian: bool = True) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        required = {"atom_pairs", "entries", "chunk_boundaries", "chunk_shapes"}
        if not required.issubset(handle):
            raise RuntimeError(f"Not a packed Hamiltonian output: {path}")
        atom_pairs, entries = handle["atom_pairs"][:], handle["entries"][:]
        boundaries, chunk_shapes = handle["chunk_boundaries"][:], handle["chunk_shapes"][:]
    if not np.array_equal(atom_pairs, expected_edge_key):
        raise RuntimeError(f"atom_pairs != edge_key: {path}")
    if len(boundaries) != len(expected_edge_key) + 1 or len(chunk_shapes) != len(expected_edge_key):
        raise RuntimeError(f"Packed edge count mismatch: {path}")
    if check_hermitian:
        validate_hermitian(path, atom_pairs, entries, boundaries, chunk_shapes)
    padded = np.zeros(shape_mask.shape, dtype=entries.dtype)
    for edge in range(len(expected_edge_key)):
        start, end = int(boundaries[edge]), int(boundaries[edge + 1])
        positions = np.flatnonzero(shape_mask[edge])
        if end - start != int(np.prod(chunk_shapes[edge])) or len(positions) != end - start:
            raise RuntimeError(f"Packed block shape mismatch at edge {edge}: {path}")
        padded[edge, positions] = entries[start:end]
    return padded


def validate_hermitian(path: Path, atom_pairs: np.ndarray, entries: np.ndarray, boundaries: np.ndarray, chunk_shapes: np.ndarray) -> None:
    """Assert paired Hamiltonian blocks are conjugate transposes before scoring."""
    indices = {tuple(int(value) for value in key): index for index, key in enumerate(atom_pairs)}
    for index, key_array in enumerate(atom_pairs):
        key = tuple(int(value) for value in key_array)
        reverse_key = (-key[0], -key[1], -key[2], key[4], key[3])
        reverse = indices.get(reverse_key)
        if reverse is None:
            raise RuntimeError(f"Missing reverse Hamiltonian block for {key}: {path}")
        if index > reverse:
            continue
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        other_start, other_end = int(boundaries[reverse]), int(boundaries[reverse + 1])
        block = entries[start:end].reshape(tuple(int(value) for value in chunk_shapes[index]))
        other = entries[other_start:other_end].reshape(tuple(int(value) for value in chunk_shapes[reverse]))
        if block.shape[::-1] != other.shape or not np.allclose(block, other.conj().T, rtol=1e-5, atol=1e-6):
            difference = float(np.max(np.abs(block - other.conj().T))) if block.shape[::-1] == other.shape else float("inf")
            raise RuntimeError(f"Hamiltonian Hermitian check failed for {key}: max_abs={difference:.3e}, {path}")


def prediction_index(root: Path, run_id: str, profile: str) -> dict[str, Path]:
    latest: dict[str, tuple[int, Path]] = {}
    for path in (root / "jobs" / run_id / profile / "outputs").rglob("hamiltonian_pred.h5"):
        state_id = path.parent.name
        modified = path.stat().st_mtime_ns
        if state_id not in latest or modified > latest[state_id][0]:
            latest[state_id] = (modified, path)
    return {state_id: item[1] for state_id, item in latest.items()}


def output_h5(root: Path, run_id: str, profile: str, state_id: str,
              predictions: dict[str, Path] | None = None) -> Path:
    if predictions is None:
        predictions = prediction_index(root, run_id, profile)
    if state_id not in predictions:
        raise FileNotFoundError(f"No packed HDF5 for {run_id}/{profile}/{state_id}")
    return predictions[state_id]


def evaluation_root(material: str) -> Path:
    configured = os.environ.get("SMOOTHNESS_EVALUATION_ROOT")
    if configured:
        return Path(configured)
    return SHARE_ROOT / material / "evaluations-v3" / "magnetic-smoothness"


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(temporary).replace(path)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    Path(temporary).replace(path)


def upsert_model_rows(path: Path, fields: list[str], model_id: str, rows: list[dict[str, object]]) -> None:
    existing: list[dict[str, object]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing = [row for row in csv.DictReader(handle) if row.get("model_id") != model_id]
    atomic_csv(path, fields, existing + rows)


def masked(value: np.ndarray, valid: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return value[edges][valid[edges]]


def profile_geometry(manifest: dict, profile: str, record_index: int,
                     archive: zipfile.ZipFile | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    names = ("edge_index", "edge_attr", "edge_key", "shape_mask", "mask")
    if archive is not None:
        return tuple(npy(archive, f"{record_index}:{field}.npy") for field in names)  # type: ignore[return-value]
    cache = input_path(manifest["profiles"][profile]["graph_path"])
    if not cache.is_file():
        raise FileNotFoundError(f"Missing infer graph cache: {cache}")
    with zipfile.ZipFile(cache) as archive:
        return tuple(npy(archive, f"{record_index}:{field}.npy") for field in names)  # type: ignore[return-value]


def update_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("metric_version") != METRIC_VERSION:
        raise RuntimeError(f"Smoothness manifest does not use the {METRIC_VERSION} protocol")
    if manifest.get("metric", {}).get("main_metric") != MAIN_METRIC:
        raise RuntimeError(f"Smoothness manifest does not use {MAIN_METRIC} as its main metric")
    return manifest


def run_metadata(material: str, run_id: str) -> dict[str, str]:
    direct = SHARE_ROOT / material / run_id / "config.toml"
    shared_config = direct if direct.is_file() else SHARE_ROOT / material / "runs-v3" / run_id / "config.toml"
    # Shared experiment runs have no stable row in the legacy index. Their
    # config and training log are the source of truth for evaluation.
    if shared_config.is_file():
        config = tomllib.loads(shared_config.read_text(encoding="utf-8"))
        advanced = config.get("model", {}).get("advanced", {})
        scheduler = config.get("process", {}).get("train", {}).get("scheduler", {})
        run_directory = shared_config.parent
        logs = sorted(run_directory.glob("outputs/*/deepx.log"), key=lambda path: path.stat().st_mtime_ns)
        validation = ""
        if logs:
            matches = re.findall(r"Epoch\s+\d+.*?Val-Loss\s+([0-9.eE+-]+)", logs[-1].read_text(encoding="utf-8", errors="replace"))
            if matches:
                validation = f"{min(float(value) for value in matches):.9e}"
        runtime_id = "shared-long" if run_id.endswith("-long") else "capacity-scan-44k"
        return {
            "run_id": run_id,
            "backbone_run": "",
            "basis_type": str(advanced.get("basis_type", "gaussian")),
            "basis_num": str(advanced.get("basis_num", 0)),
            "budget": str(scheduler.get("wcd_decay_steps", "")),
            "val_mae": validation,
            "runtime_id": runtime_id,
            "num_blocks": str(advanced.get("num_blocks", "")),
        }
    with (ROOT / material / "runs-v3.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("run_id") == run_id:
                return row
    raise RuntimeError(f"Run {run_id} is absent from {material}/runs-v3.csv")


def directional_summary(details: list[dict]) -> dict:
    selected = [row for row in details if row.get("partition") == "full_canonical"]
    tangent = [row for row in selected if row.get("direction") in {"tangent_1", "tangent_2"}]
    radial = [row for row in selected if row.get("direction") == "radial"]
    unreliable = lambda rows: sum(str(row.get("reliable", "")).lower() != "true" for row in rows)
    radial_bad, tangent_bad = unreliable(radial), unreliable(tangent)
    norms = [float(row["response_norm"]) for row in radial if row.get("response_norm") is not None]
    return {"tangent_points": len(tangent), "unreliable_tangent_points": tangent_bad,
            "radial_points": len(radial), "unreliable_radial_points": radial_bad,
            "unreliable_points": radial_bad + tangent_bad,
            "radial_sensitivity_status": "noise_limited" if radial_bad else "reliable" if radial else "unavailable",
            "radial_response_norm_min": f"{min(norms):.9e}" if norms else ""}


def accuracy_gate(material: str, metadata: dict[str, str], tolerance: float = 0.20) -> tuple[float, bool]:
    """Apply the 20% validation-MAE gate within a comparable runtime and budget."""
    candidates: list[float] = []
    with (ROOT / material / "runs-v3.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("runtime_id") != metadata.get("runtime_id") or row.get("budget") != metadata.get("budget"):
                continue
            try:
                candidates.append(float(row["val_mae"]))
            except (KeyError, TypeError, ValueError):
                continue
    if not candidates and metadata.get("runtime_id") == "capacity-scan-44k":
        scan_root = SHARE_ROOT / material / "runs-v3"
        for config_path in scan_root.glob("capacity-scan-*/config.toml"):
            try:
                config = tomllib.loads(config_path.read_text(encoding="utf-8"))
                budget = str(config["process"]["train"]["scheduler"]["wcd_decay_steps"])
                if budget != metadata.get("budget"):
                    continue
                logs = sorted((config_path.parent / "outputs").glob("*/deepx.log"), key=lambda path: path.stat().st_mtime_ns)
                if not logs:
                    continue
                matches = re.findall(r"Epoch\s+\d+.*?Val-Loss\s+([0-9.eE+-]+)", logs[-1].read_text(encoding="utf-8", errors="replace"))
                candidates.extend(float(value) for value in matches)
            except (KeyError, OSError, tomllib.TOMLDecodeError, ValueError):
                continue
    if not candidates:
        raise RuntimeError("No completed comparable validation MAE for accuracy gate")
    best = min(candidates)
    return best, float(metadata["val_mae"]) <= (1.0 + tolerance) * best


def zero_rows(root: Path, manifest: dict, run_id: str) -> list[dict[str, object]]:
    zero_records = manifest["profiles"]["zero"]["records"]
    predictions = prediction_index(root, run_id, "zero")
    rows: list[dict[str, object]] = []
    for source in manifest["structures"]:
        structure_id = source["structure_id"]
        zero_indices = [index for index, row in enumerate(zero_records) if row["source_id"] == structure_id]
        edge_index, edge_attr, edge_key, shape_mask, mask = profile_geometry(manifest, "zero", zero_indices[0])
        valid = shape_mask & mask
        values = [unpack(output_h5(root, run_id, "zero", zero_records[index]["state_id"], predictions), shape_mask, edge_key) for index in zero_indices]
        for partition, edge_mask in partitions(edge_index, edge_attr, edge_key).items():
            selected = [masked(value, valid, edge_mask) for value in values]
            reference = selected[0]
            differences = [current - reference for current in selected[1:]]
            max_abs = max(float(np.max(np.abs(difference))) for difference in differences)
            relative = max(frobenius(difference) / (frobenius(reference) + EPSILON) for difference in differences)
            rows.append({"model_id": run_id, "structure_id": structure_id, "partition": partition, "max_abs_difference": f"{max_abs:.9e}", "relative_difference": f"{relative:.9e}"})
    return rows


def _records_for_structure(manifest: dict, profile: str, structure_id: str) -> list[tuple[int, dict]]:
    return [
        (index, row)
        for index, row in enumerate(manifest["profiles"][profile]["records"])
        if str(row["source_id"]) == str(structure_id)
    ]


def zero_rows_for_structure(root: Path, manifest: dict, run_id: str,
                            structure_id: str, predictions: dict[str, Path] | None = None) -> list[dict[str, object]]:
    """Compute zero-repeat consistency for one structure while outputs are live."""
    zero_records = manifest["profiles"]["zero"]["records"]
    selected = _records_for_structure(manifest, "zero", structure_id)
    if len(selected) != 3:
        raise RuntimeError(f"Incomplete zero protocol records for {structure_id}")
    predictions = prediction_index(root, run_id, "zero") if predictions is None else predictions
    edge_index, edge_attr, edge_key, shape_mask, mask = profile_geometry(manifest, "zero", selected[0][0])
    valid = shape_mask & mask
    values = [
        unpack(output_h5(root, run_id, "zero", zero_records[index]["state_id"], predictions), shape_mask, edge_key)
        for index, _ in selected
    ]
    rows = []
    for partition, edge_mask in partitions(edge_index, edge_attr, edge_key).items():
        selected_values = [masked(value, valid, edge_mask) for value in values]
        reference = selected_values[0]
        differences = [current - reference for current in selected_values[1:]]
        max_abs = max(float(np.max(np.abs(difference))) for difference in differences)
        relative = max(frobenius(difference) / (frobenius(reference) + EPSILON) for difference in differences)
        rows.append({"model_id": run_id, "structure_id": structure_id, "partition": partition,
                     "max_abs_difference": f"{max_abs:.9e}", "relative_difference": f"{relative:.9e}"})
    return rows


def _empty_contribution() -> dict[str, object]:
    return {
        "scores": {name: [] for name in PARTITIONS},
        "directional_scores": {"radial": [], "tangent": []},
        "radial_response_squared": [], "radial_magnitude_deltas": [],
        "directional_response_squared": {name: [] for name in ("full_canonical", "onsite", "hopping")},
        "directional_response_deltas": {name: [] for name in ("full_canonical", "onsite", "hopping")},
        "directional_snr": [], "radial_snr": [],
        "unreliable_directional_points": 0, "unreliable_radial_points": 0,
    }


def _extend_contribution(target: dict[str, object], value: dict[str, object]) -> None:
    for name in ("scores", "directional_scores", "directional_response_squared", "directional_response_deltas"):
        target_map = target[name]
        value_map = value[name]
        for key in target_map:
            target_map[key].extend(value_map[key])
    for name in ("radial_response_squared", "radial_magnitude_deltas", "directional_snr", "radial_snr"):
        target[name].extend(value[name])
    for name in ("unreliable_directional_points", "unreliable_radial_points"):
        target[name] += int(value[name])


def score_structure(root: Path, manifest: dict, run_id: str, structure_id: str,
                    zero_predictions: dict[str, Path] | None = None,
                    perturb_predictions: dict[str, Path] | None = None) -> dict[str, object]:
    """Score one formal structure and return only scalar/row data."""
    zero_records = manifest["profiles"]["zero"]["records"]
    perturb_records = manifest["profiles"]["perturbations"]["records"]
    zero_selected = _records_for_structure(manifest, "zero", structure_id)
    perturb_selected = _records_for_structure(manifest, "perturbations", structure_id)
    if len(zero_selected) != 3 or len(perturb_selected) != 18:
        raise RuntimeError(f"Incomplete protocol records for {structure_id}")
    zero_predictions = prediction_index(root, run_id, "zero") if zero_predictions is None else zero_predictions
    perturb_predictions = prediction_index(root, run_id, "perturbations") if perturb_predictions is None else perturb_predictions
    perturb_index, edge_attr, edge_key, shape_mask, mask = profile_geometry(manifest, "perturbations", perturb_selected[0][0])
    valid = shape_mask & mask
    zero_geometry = profile_geometry(manifest, "zero", zero_selected[0][0])
    if not np.array_equal(edge_key, zero_geometry[2]):
        raise RuntimeError(f"Zero and perturbation geometry differ for {structure_id}")
    zero_values_full = [
        unpack(output_h5(root, run_id, "zero", zero_records[index]["state_id"], zero_predictions),
               zero_geometry[3], zero_geometry[2])
        for index, _ in zero_selected
    ]
    center = zero_values_full[0]
    records = {(str(row["direction"]), float(row["step_multiplier"]), int(row["sign"])): row
               for _, row in perturb_selected}
    perturb_values = {
        key: unpack(output_h5(root, run_id, "perturbations", record["state_id"], perturb_predictions), shape_mask, edge_key)
        for key, record in records.items()
    }
    full_edge_mask = partitions(perturb_index, edge_attr, edge_key)["full_canonical"]
    center_full = masked(center, valid, full_edge_mask)
    radial_steps = [float(value) for value in manifest.get("radial_step_multipliers", manifest["step_multipliers"])]
    tangent_steps = [float(value) for value in manifest.get("tangent_angles_deg") or manifest["step_multipliers"]]
    contribution = _empty_contribution()
    radial_samples, radial_deltas = [], []
    for multiplier in radial_steps:
        for sign in (-1, 1):
            record = records[("radial", multiplier, sign)]
            radial_samples.append(masked(perturb_values[("radial", multiplier, sign)], valid, full_edge_mask))
            radial_deltas.append(float(record.get("actual_delta", record["absolute_step"])))
    contribution["radial_response_squared"].extend(float(frobenius(sample - center_full) ** 2) for sample in radial_samples)
    contribution["radial_magnitude_deltas"].extend(radial_deltas)
    details, response_curves = [], []
    for partition, edge_mask in partitions(perturb_index, edge_attr, edge_key).items():
        zero_values = [masked(value, valid, edge_mask) for value in zero_values_full]
        zero_noise_norm = max(frobenius(value - zero_values[0]) for value in zero_values[1:])
        for direction in ("radial", "tangent_1", "tangent_2"):
            signed_steps, samples, sample_records = [], [], []
            levels = radial_steps if direction == "radial" else tangent_steps
            for multiplier in levels:
                for sign in (-1, 1):
                    record = records[(direction, multiplier, sign)]
                    signed_steps.append(sign * float(record["absolute_step"]))
                    samples.append(masked(perturb_values[(direction, multiplier, sign)], valid, edge_mask))
                    sample_records.append(record)
            center_value = masked(center, valid, edge_mask)
            se, residual_norm, response_norm = taylor_residual(center_value, np.stack(samples), np.asarray(signed_steps))
            snr = signal_to_noise(response_norm, zero_noise_norm, len(samples))
            reliable = snr >= 10.0
            details.append({"model_id": run_id, "structure_id": structure_id, "direction": direction,
                            "partition": partition, "se": f"{se:.9e}", "residual_norm": f"{residual_norm:.9e}",
                            "response_norm": f"{response_norm:.9e}", "zero_noise_norm": f"{zero_noise_norm:.9e}",
                            "snr": f"{snr:.9e}", "reliable": str(reliable).lower()})
            contribution["scores"][partition].append(se)
            if partition == "full_canonical":
                contribution["directional_scores"]["radial" if direction == "radial" else "tangent"].append(se)
            if direction == "radial":
                contribution["radial_snr"].append(snr)
                contribution["unreliable_radial_points"] += int(not reliable)
            else:
                contribution["directional_snr"].append(snr)
                contribution["unreliable_directional_points"] += int(not reliable)
                if partition in contribution["directional_response_squared"]:
                    deltas = np.asarray([abs(step) for step in signed_steps], dtype=np.float64)
                    contribution["directional_response_squared"][partition].extend(
                        float(frobenius(sample - center_value) ** 2) for sample in samples)
                    contribution["directional_response_deltas"][partition].extend(float(value) for value in deltas)
                    if partition in {"full_canonical", "onsite", "hopping"}:
                        response_partition = "full" if partition == "full_canonical" else partition
                        for record, sample in zip(sample_records, samples):
                            response_curves.append({"structure_id": structure_id, "direction": direction,
                                                    "angle_deg": float(record["sign"]) * np.degrees(abs(float(record.get("rotation_angle", record["absolute_step"])))),
                                                    "partition": response_partition, "amplitude": float(frobenius(sample - center_value))})
    return {"details": details, "zero_rows": zero_rows_for_structure(root, manifest, run_id, structure_id, zero_predictions),
            "contribution": contribution, "response_curves": response_curves}


def streaming_state_path(root: Path, run_id: str) -> Path:
    return root / "jobs" / run_id / "streaming-state.json"


def load_streaming_state(root: Path, run_id: str, manifest: dict) -> dict[str, object]:
    path = streaming_state_path(root, run_id)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("metric_version") != METRIC_VERSION or state.get("model_id") != run_id:
            raise RuntimeError(f"Streaming state identity mismatch: {path}")
        return state
    state = {"metric_version": METRIC_VERSION, "model_id": run_id,
             "structures": [str(item["structure_id"]) for item in manifest["structures"]],
             "processed_structures": [], "details": [], "zero_rows": [], "response_curves": [],
             "contribution": _empty_contribution()}
    atomic_json(path, state)
    return state


def save_streaming_state(root: Path, run_id: str, state: dict[str, object]) -> None:
    atomic_json(streaming_state_path(root, run_id), state)


def accumulate_structure(root: Path, manifest: dict, run_id: str, structure_id: str) -> dict[str, object]:
    state = load_streaming_state(root, run_id, manifest)
    if str(structure_id) in {str(value) for value in state["processed_structures"]}:
        return state
    result = score_structure(root, manifest, run_id, structure_id)
    state["details"].extend(result["details"])
    if str(structure_id) not in {str(row["structure_id"]) for row in state["zero_rows"]}:
        state["zero_rows"].extend(result["zero_rows"])
    state["response_curves"].extend(result["response_curves"])
    _extend_contribution(state["contribution"], result["contribution"])
    state["processed_structures"].append(str(structure_id))
    save_streaming_state(root, run_id, state)
    upsert_model_rows(root / "zero-consistency.csv", ZERO_FIELDS, run_id, state["zero_rows"])
    upsert_model_rows(root / "metrics-detail.csv", DETAIL_FIELDS, run_id, state["details"])
    return state


def finalize_streaming(material: str, run_id: str, accuracy_tolerance: float = 0.20) -> None:
    root = evaluation_root(material)
    manifest = update_manifest(root)
    state = load_streaming_state(root, run_id, manifest)
    expected = [str(item["structure_id"]) for item in manifest["structures"]]
    if state["processed_structures"] != expected:
        raise RuntimeError("Cannot finalize incomplete structure stream")
    contribution = state["contribution"]
    metadata = run_metadata(material, run_id)
    if os.environ.get("SMOOTHNESS_SKIP_ACCURACY_GATE") == "1":
        best_val_mae, passes_accuracy = float("nan"), True
    else:
        best_val_mae, passes_accuracy = accuracy_gate(material, metadata, accuracy_tolerance)
    directional_scores = contribution["directional_scores"]
    result = {
        "model_id": run_id, "backbone_run": metadata.get("backbone_run", ""),
        "basis_type": metadata.get("basis_type", ""), "basis_num": metadata.get("basis_num", ""),
        "budget": metadata.get("budget", ""), "val_mae": metadata.get("val_mae", ""),
        "best_val_mae": "" if not np.isfinite(best_val_mae) else f"{best_val_mae:.9e}", "accuracy_gate": str(passes_accuracy).lower(),
        "runtime_id": metadata.get("runtime_id", ""),
        "se_full": f"{mean_se(contribution['scores']['full_canonical']):.9e}",
        "se_onsite": f"{mean_se(contribution['scores']['onsite']):.9e}",
        "se_nearest": f"{mean_se(contribution['scores']['nearest_neighbor']):.9e}",
        "se_radial": f"{mean_se(directional_scores['radial']):.9e}",
        "se_tangent": f"{mean_se(directional_scores['tangent']):.9e}",
        "s_radial": f"{magnetic_response_gain_from_norms(np.asarray(contribution['radial_response_squared']), np.asarray(contribution['radial_magnitude_deltas'])):.9e}",
        "response_full": f"{magnetic_response_gain_from_norms(np.asarray(contribution['directional_response_squared']['full_canonical']), np.asarray(contribution['directional_response_deltas']['full_canonical'])):.9e}",
        "response_onsite": f"{magnetic_response_gain_from_norms(np.asarray(contribution['directional_response_squared']['onsite']), np.asarray(contribution['directional_response_deltas']['onsite'])):.9e}",
        "response_hopping": f"{magnetic_response_gain_from_norms(np.asarray(contribution['directional_response_squared']['hopping']), np.asarray(contribution['directional_response_deltas']['hopping'])):.9e}",
        "response_details_path": str(root / "response-decomposition" / f"{run_id}.json"),
        "unreliable_points": str(int(contribution["unreliable_directional_points"]) + int(contribution["unreliable_radial_points"])),
        "unreliable_directional_points": str(contribution["unreliable_directional_points"]),
        "unreliable_radial_points": str(contribution["unreliable_radial_points"]),
        "directional_snr_median": f"{float(np.median(contribution['directional_snr'])):.9e}",
        "directional_snr_min": f"{float(np.min(contribution['directional_snr'])):.9e}",
        "radial_snr_median": f"{float(np.median(contribution['radial_snr'])):.9e}",
        "radial_snr_min": f"{float(np.min(contribution['radial_snr'])):.9e}",
        "metric_version": METRIC_VERSION, "total_points": str(len(contribution["scores"]["full_canonical"])), "status": "done",
    }
    quality = directional_summary(state["details"])
    result["unreliable_points"] = str(quality["unreliable_points"])
    result["unreliable_directional_points"] = str(quality["unreliable_tangent_points"])
    result["unreliable_radial_points"] = str(quality["unreliable_radial_points"])
    upsert_model_rows(root / "metrics-detail.csv", DETAIL_FIELDS, run_id, state["details"])
    upsert_model_rows(root / "results.csv", RESULT_FIELDS, run_id, [result])
    response_path = root / "response-decomposition" / f"{run_id}.json"
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps({"model_id": run_id, "metric_version": METRIC_VERSION,
        "fixed_magnitude": True, "summary": {key: result[f"response_{key}"] for key in ("full", "onsite", "hopping")},
        "orbital_pair": {"status": "unavailable", "reason": "packed HDF5 has no explicit orbital-pair metadata"},
        "spin_block": {"status": "unavailable", "reason": "packed HDF5 has no explicit spin-block metadata"}}, indent=2) + "\n", encoding="utf-8")
    state["status"] = "complete"
    save_streaming_state(root, run_id, state)


def cleanup_structure_outputs(root: Path, run_id: str, profile: str, state_ids: list[str]) -> None:
    """Release only the completed structure's reproducible HDF5 predictions."""
    base = root / "jobs" / run_id / profile / "outputs"
    predictions = prediction_index(root, run_id, profile)
    for state_id in state_ids:
        path = predictions.get(str(state_id))
        if path is None:
            raise FileNotFoundError(f"Missing prediction for cleanup: {run_id}/{profile}/{state_id}")
        if path.is_symlink() or not path.is_file() or path.name != "hamiltonian_pred.h5":
            raise RuntimeError(f"Refusing unsafe inference cleanup: {path}")
        parent = path.parent
        protected = [item for item in parent.rglob("*") if item.name in {"params", "states", "train.toml", "variables.json"} or ".pytree" in item.name]
        if protected:
            raise RuntimeError(f"Protected model evidence inside inference output: {protected}")
        path.unlink()
        current = parent
        while current != base and current.is_dir():
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent
    gc.collect()


def evaluate_zero(material: str, run_id: str) -> None:
    root = evaluation_root(material)
    manifest = update_manifest(root)
    upsert_model_rows(root / "zero-consistency.csv", ZERO_FIELDS, run_id, zero_rows(root, manifest, run_id))


def evaluate_zero_structure(root: Path, manifest: dict, run_id: str, structure_id: str) -> dict[str, object]:
    """Persist zero-repeat consistency immediately after one structure's inference."""
    state = load_streaming_state(root, run_id, manifest)
    rows = zero_rows_for_structure(root, manifest, run_id, structure_id)
    existing = {str(row["structure_id"]) for row in state["zero_rows"]}
    if str(structure_id) not in existing:
        state["zero_rows"].extend(rows)
        save_streaming_state(root, run_id, state)
    upsert_model_rows(root / "zero-consistency.csv", ZERO_FIELDS, run_id, state["zero_rows"])
    return state


def evaluate(material: str, run_id: str, accuracy_tolerance: float = 0.20) -> None:
    root = evaluation_root(material)
    manifest = update_manifest(root)
    zero_records = manifest["profiles"]["zero"]["records"]
    perturb_records = manifest["profiles"]["perturbations"]["records"]
    zero_predictions = prediction_index(root, run_id, "zero")
    perturb_predictions = prediction_index(root, run_id, "perturbations")
    details: list[dict[str, object]] = []
    scores = {name: [] for name in PARTITIONS}
    directional_scores = {"radial": [], "tangent": []}
    radial_response_squared: list[float] = []
    radial_magnitude_deltas: list[float] = []
    directional_response_squared = {name: [] for name in ("full_canonical", "onsite", "hopping")}
    directional_response_deltas = {name: [] for name in ("full_canonical", "onsite", "hopping")}
    directional_snr: list[float] = []
    radial_snr: list[float] = []
    unreliable_directional_points = 0
    unreliable_radial_points = 0
    radial_steps = [float(value) for value in manifest.get("radial_step_multipliers", manifest["step_multipliers"])]
    tangent_steps = [float(value) for value in manifest.get("tangent_angles_deg") or manifest["step_multipliers"]]
    for source in manifest["structures"]:
        structure_id = source["structure_id"]
        zero_indices = [index for index, row in enumerate(zero_records) if row["source_id"] == structure_id]
        perturb_indices = [index for index, row in enumerate(perturb_records) if row["source_id"] == structure_id]
        if len(zero_indices) != 3 or len(perturb_indices) != 18:
            raise RuntimeError(f"Incomplete protocol records for {structure_id}")
        edge_index, edge_attr, edge_key, shape_mask, mask = profile_geometry(manifest, "perturbations", perturb_indices[0])
        valid = shape_mask & mask
        zero_geometry = profile_geometry(manifest, "zero", zero_indices[0])
        if not np.array_equal(edge_key, zero_geometry[2]):
            raise RuntimeError(f"Zero and perturbation geometry differ for {structure_id}")
        zero_values_full = [
            unpack(output_h5(root, run_id, "zero", zero_records[index]["state_id"], zero_predictions), zero_geometry[3], zero_geometry[2])
            for index in zero_indices
        ]
        center = zero_values_full[0]
        records = {(str(row["direction"]), float(row["step_multiplier"]), int(row["sign"])): row for row in (perturb_records[index] for index in perturb_indices)}
        perturb_values = {
            key: unpack(output_h5(root, run_id, "perturbations", record["state_id"], perturb_predictions), shape_mask, edge_key)
            for key, record in records.items()
        }
        full_edge_mask = partitions(edge_index, edge_attr, edge_key)["full_canonical"]
        center_full = masked(center, valid, full_edge_mask)
        radial_samples = []
        radial_deltas = []
        for multiplier in radial_steps:
            for sign in (-1, 1):
                record = records[("radial", multiplier, sign)]
                radial_samples.append(masked(perturb_values[("radial", multiplier, sign)], valid, full_edge_mask))
                radial_deltas.append(float(record.get("actual_delta", record["absolute_step"])))
        radial_response_squared.extend(
            float(frobenius(sample - center_full) ** 2) for sample in radial_samples
        )
        radial_magnitude_deltas.extend(radial_deltas)
        for partition, edge_mask in partitions(edge_index, edge_attr, edge_key).items():
            zero_values = [masked(value, valid, edge_mask) for value in zero_values_full]
            zero_noise_norm = max(frobenius(value - zero_values[0]) for value in zero_values[1:])
            for direction in ("radial", "tangent_1", "tangent_2"):
                signed_steps: list[float] = []
                samples: list[np.ndarray] = []
                levels = radial_steps if direction == "radial" else tangent_steps
                for multiplier in levels:
                    for sign in (-1, 1):
                        record = records[(direction, multiplier, sign)]
                        signed_steps.append(sign * float(record["absolute_step"]))
                        samples.append(masked(perturb_values[(direction, multiplier, sign)], valid, edge_mask))
                center_value = masked(center, valid, edge_mask)
                se, residual_norm, response_norm = taylor_residual(center_value, np.stack(samples), np.asarray(signed_steps))
                snr = signal_to_noise(response_norm, zero_noise_norm, len(samples))
                reliable = snr >= 10.0
                details.append({"model_id": run_id, "structure_id": structure_id, "direction": direction, "partition": partition, "se": f"{se:.9e}", "residual_norm": f"{residual_norm:.9e}", "response_norm": f"{response_norm:.9e}", "zero_noise_norm": f"{zero_noise_norm:.9e}", "snr": f"{snr:.9e}", "reliable": str(reliable).lower()})
                scores[partition].append(se)
                if partition == "full_canonical":
                    directional_scores["radial" if direction == "radial" else "tangent"].append(se)
                if direction == "radial":
                    radial_snr.append(snr)
                    unreliable_radial_points += int(not reliable)
                else:
                    directional_snr.append(snr)
                    unreliable_directional_points += int(not reliable)
                    if partition in directional_response_squared:
                        deltas = np.asarray([abs(step) for step in signed_steps], dtype=np.float64)
                        directional_response_squared[partition].extend(
                            float(frobenius(sample - center_value) ** 2) for sample in samples
                        )
                        directional_response_deltas[partition].extend(float(value) for value in deltas)
    metadata = run_metadata(material, run_id)
    if os.environ.get("SMOOTHNESS_SKIP_ACCURACY_GATE") == "1":
        best_val_mae, passes_accuracy = float("nan"), True
    else:
        best_val_mae, passes_accuracy = accuracy_gate(material, metadata, accuracy_tolerance)
    result = {
        "model_id": run_id, "backbone_run": metadata.get("backbone_run", ""),
        "basis_type": metadata.get("basis_type", ""), "basis_num": metadata.get("basis_num", ""),
        "budget": metadata.get("budget", ""), "val_mae": metadata.get("val_mae", ""),
        "best_val_mae": "" if not np.isfinite(best_val_mae) else f"{best_val_mae:.9e}", "accuracy_gate": str(passes_accuracy).lower(),
        "runtime_id": metadata.get("runtime_id", ""), "se_full": f"{mean_se(scores['full_canonical']):.9e}",
        "se_onsite": f"{mean_se(scores['onsite']):.9e}",
        "se_nearest": f"{mean_se(scores['nearest_neighbor']):.9e}",
        "se_radial": f"{mean_se(directional_scores['radial']):.9e}",
        "se_tangent": f"{mean_se(directional_scores['tangent']):.9e}",
        "s_radial": f"{magnetic_response_gain_from_norms(np.asarray(radial_response_squared), np.asarray(radial_magnitude_deltas)):.9e}",
        # Directional response is descriptive, normalized by the imposed fixed-|m| endpoint displacement.
        "response_full": f"{magnetic_response_gain_from_norms(np.asarray(directional_response_squared['full_canonical']), np.asarray(directional_response_deltas['full_canonical'])):.9e}",
        "response_onsite": f"{magnetic_response_gain_from_norms(np.asarray(directional_response_squared['onsite']), np.asarray(directional_response_deltas['onsite'])):.9e}",
        "response_hopping": f"{magnetic_response_gain_from_norms(np.asarray(directional_response_squared['hopping']), np.asarray(directional_response_deltas['hopping'])):.9e}",
        "response_details_path": str(root / "response-decomposition" / f"{run_id}.json"),
        "unreliable_points": str(unreliable_directional_points + unreliable_radial_points),
        "unreliable_directional_points": str(unreliable_directional_points),
        "unreliable_radial_points": str(unreliable_radial_points),
        "directional_snr_median": f"{float(np.median(directional_snr)):.9e}",
        "directional_snr_min": f"{float(np.min(directional_snr)):.9e}",
        "radial_snr_median": f"{float(np.median(radial_snr)):.9e}",
        "radial_snr_min": f"{float(np.min(radial_snr)):.9e}",
        "metric_version": METRIC_VERSION,
        "total_points": str(len(scores["full_canonical"])), "status": "done",
    }
    quality = directional_summary(details)
    result["unreliable_points"] = str(quality["unreliable_points"])
    result["unreliable_directional_points"] = str(quality["unreliable_tangent_points"])
    result["unreliable_radial_points"] = str(quality["unreliable_radial_points"])
    upsert_model_rows(root / "metrics-detail.csv", DETAIL_FIELDS, run_id, details)
    upsert_model_rows(root / "results.csv", RESULT_FIELDS, run_id, [result])
    response_path = root / "response-decomposition" / f"{run_id}.json"
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps({
        "model_id": run_id,
        "metric_version": METRIC_VERSION,
        "fixed_magnitude": True,
        "summary": {key: result[f"response_{key}"] for key in ("full", "onsite", "hopping")},
        "orbital_pair": {"status": "unavailable", "reason": "packed HDF5 has no explicit orbital-pair metadata"},
        "spin_block": {"status": "unavailable", "reason": "packed HDF5 has no explicit spin-block metadata"},
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("run_id")
    parser.add_argument("--zero-only", action="store_true")
    parser.add_argument("--zero-structure")
    parser.add_argument("--structure")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--accuracy-gate", type=float, default=0.20)
    args = parser.parse_args()
    root = evaluation_root(args.material)
    if args.initialize:
        update_manifest(root)
    elif args.zero_structure:
        manifest = update_manifest(root)
        evaluate_zero_structure(root, manifest, args.run_id, args.zero_structure)
    elif args.structure:
        manifest = update_manifest(root)
        accumulate_structure(root, manifest, args.run_id, args.structure)
    elif args.finalize:
        finalize_streaming(args.material, args.run_id, accuracy_tolerance=args.accuracy_gate)
    elif args.zero_only:
        evaluate_zero(args.material, args.run_id)
    else:
        if not 0.0 <= args.accuracy_gate < 1.0:
            parser.error("--accuracy-gate must be in [0, 1)")
        evaluate(args.material, args.run_id, args.accuracy_gate)


if __name__ == "__main__":
    main()
