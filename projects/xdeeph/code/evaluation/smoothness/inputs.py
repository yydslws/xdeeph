#!/share/lws/environments/deeph/bin/python
"""Create immutable v3 magnetic-moment screen inputs from validation graphs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from analysis.directional_metric_benchmark import direction_protocol


from common.paths import project_root

ROOT = project_root() / "runs"
COMMON_FIELDS = ("structure_id", "lattice", "x", "pos", "edge_index", "edge_attr", "edge_key", "label", "shape_mask", "mask", "magmom")
GRAPH_FIELDS = {
    "HwithM": COMMON_FIELDS,
    "HSwithM": COMMON_FIELDS + ("overlap",),
}
PROFILES = {"zero": 3, "perturbations": 18}
BENCHMARK_PROTOCOL = "directional-response-v1"
LOCAL_SCALES_DEG = (2.5, 5.0, 10.0, 20.0)
NIBR2_TANGENT_ANGLES = (5.0, 10.0, 20.0)
STEP_MULTIPLIERS = (0.1, 0.25, 0.5)
MAIN_METRIC = "se_tangent"


def metric_metadata() -> dict[str, object]:
    return {
        "version": "se-taylor-v1",
        "main_metric": MAIN_METRIC,
        "formal_metrics": {
            "val_mae": {"name": "Hamiltonian Prediction Error", "direction": "lower_is_better"},
            "se_tangent": {"name": "Directional Taylor Residual", "direction": "lower_is_better"},
            "s_radial": {
                "name": "Magnetic Response Gain",
                "direction": "descriptive_only",
                "formula": "sqrt(mean(||H(s)-H(0)||_F^2)) / sqrt(mean((Delta|m|_s)^2))",
                "aggregation": "equal weight over all nonzero signed radial samples and validation structures on full-canonical edges",
                "unit": "eV / mu_B",
                "ranking": "never rank or optimize by this value",
            },
        },
        "epsilon": 1e-12,
        "main_aggregation": "arithmetic mean of normalized fixed-H(0) cubic Taylor-fit residuals over 4 structures x 2 tangent directions on full canonical edges",
        "fit": "H(s) - H(0) = A1*s + A2*s^2 + A3*s^3, least-squares over six signed perturbations",
        "perturbation_geometry": {
            "radial": "m -> m +/- h * m / |m|; changes only magnetic-moment magnitude",
            "tangent": "Rodrigues rotation with endpoint chord h; preserves |m| exactly",
        },
        "reliability": "SNR = six-point response norm / (sqrt(6) * maximum zero-repeat difference norm); SNR < 10 is unreliable only and never changes SE",
        "comparison_policy": "Compare SE_tangent only among models with validation MAE <= 1.20 times the best comparable validation MAE",
        "diagnostic_metrics": {
            "se_full": "overall full-canonical diagnostic; not the primary ranking metric",
            "se_radial": "radial Taylor residual diagnostic; not Magnetic Response Gain and never a ranking metric",
            "se_onsite": "onsite source-localization diagnostic",
            "se_nearest": "nearest-neighbor source-localization diagnostic",
        },
        "diagnostic_partitions": ["onsite", "nearest_neighbor"],
        "zero_policy": "identical-input consistency gate only; never included in SE",
    }


def material_info(material: str) -> tuple[str, str]:
    if material == "CrI3":
        return "CrI3-mag", "HwithM"
    if material == "NiBr2":
        return "NiBr2-mag", "HSwithM"
    raise ValueError(f"Unsupported material: {material}")


def graph_fields(graph_type: str) -> tuple[str, ...]:
    try:
        return GRAPH_FIELDS[graph_type]
    except KeyError as error:
        raise ValueError(f"Unsupported graph type: {graph_type}") from error


def profile_graph_path(evaluation_root: Path, dataset_name: str, graph_type: str, profile: str) -> Path:
    """Return the exact cache path DeepH infer resolves for one profile."""
    return evaluation_root / "inputs" / profile / "graph" / f"{dataset_name}.infer-{graph_type}.memory.npz"


def resolve_evaluation_root(material: str, override: Path | None = None) -> Path:
    """Resolve an isolated root while preserving the legacy default."""
    if override is not None:
        return override
    configured = os.environ.get("SMOOTHNESS_EVALUATION_ROOT")
    if configured:
        return Path(configured)
    return ROOT / material / "evaluations-v3" / "magnetic-smoothness"


def npy(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def npy_bytes(value: np.ndarray) -> bytes:
    handle = io.BytesIO()
    np.save(handle, value, allow_pickle=False)
    return handle.getvalue()


def digest(value: np.ndarray) -> str:
    data = np.ascontiguousarray(value)
    hash_value = hashlib.sha256()
    hash_value.update(str(data.dtype).encode())
    hash_value.update(str(data.shape).encode())
    hash_value.update(memoryview(data).cast("B"))
    return hash_value.hexdigest()


def to_cartesian(magmom: np.ndarray) -> np.ndarray:
    magnitude = magmom[:, 1].astype(np.float64)
    theta, phi = np.deg2rad(magmom[:, 2]), np.deg2rad(magmom[:, 3])
    return np.column_stack((magnitude * np.sin(theta) * np.cos(phi), magnitude * np.sin(theta) * np.sin(phi), magnitude * np.cos(theta)))


def from_cartesian(template: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    result = template.copy()
    magnitude = np.linalg.norm(vectors, axis=1)
    valid = magnitude > 1e-12
    theta = np.zeros_like(magnitude)
    phi = np.zeros_like(magnitude)
    theta[valid] = np.rad2deg(np.arccos(np.clip(vectors[valid, 2] / magnitude[valid], -1, 1)))
    phi[valid] = np.rad2deg(np.arctan2(vectors[valid, 1], vectors[valid, 0]))
    result[:, 1], result[:, 2], result[:, 3] = magnitude, theta, phi
    return result


def perpendicular(vector: np.ndarray) -> np.ndarray:
    unit = vector / np.linalg.norm(vector)
    for axis in np.eye(3):
        candidate = axis - unit * np.dot(axis, unit)
        if np.linalg.norm(candidate) > 1e-8:
            return candidate / np.linalg.norm(candidate)
    raise RuntimeError("No stable tangent direction for target magnetic moment")


def directions(vector: np.ndarray) -> dict[str, np.ndarray]:
    radial = vector / np.linalg.norm(vector)
    tangent_1 = perpendicular(vector)
    tangent_2 = np.cross(radial, tangent_1)
    return {"radial": radial, "tangent_1": tangent_1, "tangent_2": tangent_2}


def source_output(material: str) -> Path:
    runs = ROOT / material / "runs-v3"
    matches = sorted(runs.glob("baseline/outputs/*/dataset_split.json"), key=lambda item: item.stat().st_mtime_ns)
    if not matches:
        raise FileNotFoundError(f"No completed v3 baseline split for {material}")
    return matches[-1]


def resolve_tangent_angles(material: str, value: str | None) -> tuple[float, ...] | None:
    if value is not None:
        return validate_tangent_levels(tuple(float(item.strip()) for item in value.split(",")), angles=True)
    return NIBR2_TANGENT_ANGLES if material == "NiBr2" else None


def validate_tangent_levels(levels, *, angles=False) -> tuple[float, ...]:
    values = tuple(float(value) for value in levels)
    if (len(values) != 3 or any(not np.isfinite(v) or v <= 0 for v in values)
            or any(a >= b for a, b in zip(values, values[1:]))
            or (angles and any(v >= 180 for v in values))):
        raise ValueError("Tangent scales require three finite, positive, strictly increasing values"
                         + (" below 180 degrees" if angles else ""))
    return values


def select_records(archive: zipfile.ZipFile, validation: list[str]) -> list[tuple[str, int, int, float]]:
    identifiers = npy(archive, "__info__:all_structure_id.npy")
    positions = {str(identifier): index for index, identifier in enumerate(identifiers)}
    candidates: list[tuple[str, int, int, float]] = []
    for structure_id in validation:
        index = positions.get(str(structure_id))
        if index is None:
            raise RuntimeError(f"Validation structure missing from graph cache: {structure_id}")
        magmom = npy(archive, f"{index}:magmom.npy")
        magnetic = np.flatnonzero((magmom[:, 0] == 1) & (magmom[:, 1] > 1e-12))
        if not len(magnetic):
            continue
        magnitude = float(np.mean(magmom[magnetic, 1]))
        candidates.append((str(structure_id), index, int(magnetic[0]), magnitude))
    if len(candidates) < 4:
        raise RuntimeError(f"Need four magnetic validation structures, found {len(candidates)}")
    ordered = sorted(candidates, key=lambda item: (item[3], item[0]))
    chosen_indices = np.linspace(0, len(ordered) - 1, 4).round().astype(int)
    return [ordered[index] for index in chosen_indices]


def training_moment_std(archive: zipfile.ZipFile, training: list[str]) -> float:
    identifiers = npy(archive, "__info__:all_structure_id.npy")
    positions = {str(identifier): index for index, identifier in enumerate(identifiers)}
    magnitudes: list[float] = []
    for structure_id in training:
        index = positions.get(str(structure_id))
        if index is None:
            raise RuntimeError(f"Training structure missing from graph cache: {structure_id}")
        magmom = npy(archive, f"{index}:magmom.npy")
        selected = magmom[(magmom[:, 0] == 1) & (magmom[:, 1] > 1e-12), 1]
        magnitudes.extend(float(value) for value in selected)
    sigma = float(np.std(np.asarray(magnitudes, dtype=np.float64)))
    if not np.isfinite(sigma) or sigma <= 0:
        raise RuntimeError("Training magnetic-moment standard deviation must be positive")
    return sigma


def step_label(multiplier: float) -> str:
    return f"s{multiplier:.2f}".replace(".", "p")


def rotate(vector: np.ndarray, tangent: np.ndarray, chord: float, sign: int) -> tuple[np.ndarray, float]:
    """Rotate ``vector`` toward a tangent direction by an exact chord length."""
    magnitude = float(np.linalg.norm(vector))
    if not np.isfinite(chord) or chord < 0 or chord > 2.0 * magnitude:
        raise ValueError(f"Tangent displacement {chord} is invalid for moment magnitude {magnitude}")
    # A rotation by theta moves the endpoint by 2 R sin(theta / 2).
    angle = 2.0 * float(np.arcsin(chord / (2.0 * magnitude)))
    unit = vector / magnitude
    axis = np.cross(unit, tangent)
    axis /= np.linalg.norm(axis)
    signed_angle = sign * angle
    # Rodrigues' formula. axis . vector is zero for the constructed tangent plane.
    rotated = vector * np.cos(signed_angle) + np.cross(axis, vector) * np.sin(signed_angle)
    return rotated, signed_angle


def profile_states(
    magmom: np.ndarray,
    target: int,
    source_id: str,
    sigma_m: float,
    tangent_angles_deg: tuple[float, ...] | None = None,
    *,
    tangent_step_multipliers: tuple[float, ...] | None = None,
) -> list[dict[str, object]]:
    if tangent_angles_deg is not None and tangent_step_multipliers is not None:
        raise ValueError("Specify tangent angles or tangent step multipliers, not both")
    if tangent_angles_deg is not None:
        tangent_angles_deg = validate_tangent_levels(tangent_angles_deg, angles=True)
    if tangent_step_multipliers is not None:
        tangent_step_multipliers = validate_tangent_levels(tangent_step_multipliers)
    vectors = to_cartesian(magmom)
    moment = float(np.linalg.norm(vectors[target]))
    result: list[dict[str, object]] = []
    for replicate in ("a", "b", "c"):
        result.append({"name": f"zero-{replicate}", "profile": "zero", "magmom": magmom.copy(), "step_multiplier": 0.0, "absolute_step": 0.0, "relative_step": 0.0, "direction": None, "mode": "zero", "sign": 0, "rotation_angle": 0.0, "actual_delta": 0.0})
    for direction_name, direction in directions(vectors[target]).items():
        levels = (tangent_angles_deg or tangent_step_multipliers or STEP_MULTIPLIERS) if direction_name != "radial" else STEP_MULTIPLIERS
        for level in levels:
            multiplier = float(level)
            absolute_step = multiplier * sigma_m
            for sign, suffix in ((1, "plus"), (-1, "minus")):
                changed = vectors.copy()
                if direction_name == "radial":
                    changed[target] += sign * absolute_step * direction
                    rotation_angle = 0.0
                    mode = "radial"
                else:
                    if tangent_angles_deg is not None:
                        absolute_step = 2.0 * moment * float(np.sin(np.deg2rad(multiplier) / 2.0))
                    changed[target], rotation_angle = rotate(vectors[target], direction, absolute_step, sign)
                    mode = "rotation"
                serialized = from_cartesian(magmom, changed)
                modified_magmom = magmom.copy()
                modified_magmom[target, 1:] = serialized[target, 1:]
                actual = to_cartesian(modified_magmom)[target]
                exact_label = (tangent_step_multipliers is not None or float(f"{multiplier:.2f}") != multiplier) and direction_name != "radial"
                label = ("s" + repr(multiplier).replace(".", "p")) if exact_label else step_label(multiplier)
                result.append({
                    "name": f"{direction_name}-{label}-{suffix}",
                    "profile": "perturbations",
                    "magmom": modified_magmom,
                    "step_multiplier": multiplier,
                    "tangent_angle_deg": multiplier if direction_name != "radial" and tangent_angles_deg is not None else None,
                    "absolute_step": absolute_step,
                    "relative_step": absolute_step / moment,
                    "direction": direction_name,
                    "mode": mode,
                    "sign": sign,
                    "rotation_angle": rotation_angle,
                    "actual_delta": float(np.linalg.norm(actual - vectors[target])),
                })
    for state in result:
        state["state_id"] = f"{source_id}__{state['name']}"
    return result


def benchmark_direction_states(magmom: np.ndarray, target: int, structure_id: str) -> list[dict[str, object]]:
    """Serialize fixed-|m| full/local benchmark states for graph generation."""
    if direction_protocol is None:
        raise RuntimeError("directional_metric_benchmark is not importable")
    vectors = to_cartesian(magmom)
    protocol = direction_protocol(vectors[target], structure_id)
    states = []
    for index, item in enumerate(protocol["records"]):
        changed = magmom.copy()
        target_vector = np.asarray(item["vector"], dtype=np.float64)
        converted_target = np.zeros((1, 4), dtype=np.float64)
        converted_target[0, 0] = magmom[target, 0]
        converted_target[0, 1:] = from_cartesian(magmom[target:target + 1], target_vector.reshape(1, 3))[0, 1:]
        changed[target, 1:] = converted_target[0, 1:]
        states.append({"state_id": f"{structure_id}__benchmark-{index:04d}",
                       "profile": item["profile"], "path_id": item["path_id"],
                       "angle_deg": item["angle_deg"], "azimuth_deg": item.get("azimuth_deg"),
                       "magmom": changed, "magnitude": protocol["magnitude"]})
    return states


def build_benchmark_inputs(material: str, evaluation_root: Path) -> Path:
    """Write the fixed-|m| full/local graph caches and benchmark manifest."""
    dataset, graph_type = material_info(material)
    source_cache = ROOT / material / "graph" / f"{dataset}.train-{graph_type}.memory.npz"
    split_path = source_output(material)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    fields = graph_fields(graph_type)
    existing_manifest = json.loads((evaluation_root / "manifest.json").read_text(encoding="utf-8")) if (evaluation_root / "manifest.json").is_file() else None
    if existing_manifest and existing_manifest.get("profiles"):
        return evaluation_root / "manifest.json"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    structures: list[dict[str, object]] = []
    profiles: dict[str, list[dict[str, object]]] = {"full_rotation": [], "local_tangent": []}
    with zipfile.ZipFile(source_cache) as archive:
        for structure_id, source_index, target, magnitude in select_records(archive, split["validate"]):
            arrays = {field: npy(archive, f"{source_index}:{field}.npy") for field in fields}
            states = benchmark_direction_states(arrays["magmom"], target, structure_id)
            structures.append({"structure_id": structure_id, "source_graph_index": source_index,
                               "target_magnetic_atom": target, "magnitude": magnitude,
                               "state_count": len(states)})
            for state in states:
                state["structure_id"] = structure_id
                state["source_arrays"] = arrays
                state["source_index"] = source_index
                profiles[str(state["profile"])].append(state)
        for profile, records in profiles.items():
            dataset_name = f"{material}-directional-benchmark-{profile}"
            destination = profile_graph_path(evaluation_root, dataset_name, graph_type, profile)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as target_zip:
                for info in archive.infolist():
                    name = info.filename
                    if name.split(":", 1)[0].isdigit() or name.startswith("__num_graphs__") or name.startswith("__info__:node_num_list") or name.startswith("__info__:edge_num_list") or name.startswith("__info__:structure_num") or name.startswith("__info__:all_structure_id"):
                        continue
                    target_zip.writestr(name, archive.read(name))
                target_zip.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
                for graph_index, record in enumerate(records):
                    arrays = record["source_arrays"]
                    for field in fields:
                        value = np.asarray(record["state_id"]) if field == "structure_id" else record["magmom"] if field == "magmom" else arrays[field]
                        target_zip.writestr(f"{graph_index}:{field}.npy", npy_bytes(value))
                target_zip.writestr("__info__:node_num_list.npy", npy_bytes(np.asarray([record["source_arrays"]["x"].shape[0] for record in records], dtype=np.int64)))
                target_zip.writestr("__info__:edge_num_list.npy", npy_bytes(np.asarray([record["source_arrays"]["edge_index"].shape[1] for record in records], dtype=np.int64)))
                target_zip.writestr("__info__:structure_num.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
                target_zip.writestr("__info__:all_structure_id.npy", npy_bytes(np.asarray([str(record["state_id"]) for record in records])))
            for record in records:
                record.pop("source_arrays")
                record["source_id"] = record["structure_id"]
                record["magmom_sha256"] = digest(np.asarray(record.pop("magmom")))
        manifest = {"protocol_id": BENCHMARK_PROTOCOL, "material": material, "graph_type": graph_type,
                    "source_cache": str(source_cache), "validation_split": str(split_path),
                    "block_metadata": {"status": "unavailable", "source": "hdf5_or_sidecar_only",
                                       "required_fields": ["block_type", "atom_indices", "spin_block", "orbital_pair"]},
                    "full_rotation": {"step_deg": 5.0, "unique_points": 72, "closure_point": True},
                    "local_tangent": {"azimuths_deg": [0.0, 45.0, 90.0, 135.0], "scales_deg": list(LOCAL_SCALES_DEG)},
                    "structures": structures, "profiles": {}}
        for profile, records in profiles.items():
            dataset_name = f"{material}-directional-benchmark-{profile}"
            manifest["profiles"][profile] = {"dataset_name": dataset_name,
                "input_dir": str(evaluation_root / "inputs" / profile),
                "graph_path": str(profile_graph_path(evaluation_root, dataset_name, graph_type, profile)),
                "state_count": len(records), "records": records}
    manifest_path = evaluation_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_profile(path: Path, records: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    with zipfile.ZipFile(path) as archive:
        if int(npy(archive, "__num_graphs__.npy")) != len(records):
            raise RuntimeError(f"Incorrect graph count: {path}")
        for graph_index, record in enumerate(records):
            arrays = record["source_arrays"]
            target = int(record["target_index"])
            changed = np.flatnonzero(np.any(record["magmom"] != arrays["magmom"], axis=1))
            if record["profile"] == "zero" and changed.size:
                raise RuntimeError(f"Zero state changed magnetic input: {record['state_id']}")
            if record["profile"] == "perturbations" and changed.tolist() != [target]:
                raise RuntimeError(f"Perturbation changed wrong magnetic input: {record['state_id']}")
            if record["profile"] == "perturbations":
                before = to_cartesian(arrays["magmom"])[target]
                after = to_cartesian(record["magmom"])[target]
                if not np.isclose(np.linalg.norm(after - before), float(record["actual_delta"]), rtol=1e-6, atol=1e-8):
                    raise RuntimeError(f"Wrong magnetic displacement: {record['state_id']}")
                if record["mode"] == "rotation" and not np.isclose(np.linalg.norm(after), np.linalg.norm(before), rtol=1e-6, atol=1e-7):
                    raise RuntimeError(f"Rotation changed magnetic-moment magnitude: {record['state_id']}")
            for field in fields:
                actual = npy(archive, f"{graph_index}:{field}.npy")
                if field == "structure_id":
                    if actual.item() != record["state_id"]:
                        raise RuntimeError(f"Wrong state id: {record['state_id']}")
                    continue
                if field == "magmom":
                    if not np.array_equal(actual, record["magmom"]):
                        raise RuntimeError(f"Magnetic state changed while writing: {record['state_id']}")
                    continue
                if not np.array_equal(actual, arrays[field]):
                    raise RuntimeError(f"Structural field changed: {field} in {record['state_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    parser.add_argument("--evaluation-root", type=Path)
    parser.add_argument("--split-path", type=Path)
    parser.add_argument("--source-cache", type=Path)
    tangent_options = parser.add_mutually_exclusive_group()
    tangent_options.add_argument("--tangent-angles-deg", help="Comma-separated tangent rotation angles")
    tangent_options.add_argument("--tangent-step-multipliers", help="Three comma-separated tangent steps in sigma_m units; radial steps unchanged")
    parser.add_argument("--pilot-reference-model")
    parser.add_argument("--pilot-window-index", type=int)
    parser.add_argument("--benchmark", action="store_true", help="build fixed-magnitude full/local benchmark inputs")
    args = parser.parse_args()
    if args.benchmark:
        print(build_benchmark_inputs(args.material, resolve_evaluation_root(args.material, args.evaluation_root)))
        return
    dataset, graph_type = material_info(args.material)
    try:
        tangent_steps = validate_tangent_levels(tuple(float(v) for v in args.tangent_step_multipliers.split(","))) if args.tangent_step_multipliers is not None else None
        tangent_angles = None if tangent_steps is not None else resolve_tangent_angles(args.material, args.tangent_angles_deg)
    except ValueError as error:
        parser.error(str(error))
    evaluation_root = resolve_evaluation_root(args.material, args.evaluation_root)
    manifest_path = evaluation_root / "manifest.json"
    if manifest_path.exists() or (evaluation_root / "inputs").exists():
        raise FileExistsError(f"Refusing to overwrite existing smoothness inputs under {evaluation_root}")
    source_cache = args.source_cache or project_root() / "datasets" / f"{args.material}-graph" / f"{dataset}.train-{graph_type}.memory.npz"
    split_path = args.split_path or source_output(args.material)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    validation, training = split["validate"], split["train"]
    fields = graph_fields(graph_type)
    with zipfile.ZipFile(source_cache) as archive:
        selections = select_records(archive, validation)
        sigma_m = training_moment_std(archive, training)
        structures: list[dict[str, object]] = []
        by_profile: dict[str, list[dict[str, object]]] = {name: [] for name in PROFILES}
        for structure_id, source_index, target, magnitude in selections:
            arrays = {field: npy(archive, f"{source_index}:{field}.npy") for field in fields}
            states = profile_states(arrays["magmom"], target, structure_id, sigma_m, tangent_angles, tangent_step_multipliers=tangent_steps)
            structures.append({"structure_id": structure_id, "source_graph_index": source_index, "target_magnetic_atom": target, "mean_magnetic_moment": magnitude, "invariant_hashes": {field: digest(value) for field, value in arrays.items() if field != "magmom"}})
            for state in states:
                state["source_id"], state["source_index"], state["target_index"] = structure_id, source_index, target
                state["source_arrays"] = arrays
                by_profile[str(state["profile"])].append(state)
        for profile, records in by_profile.items():
            dataset_name = f"{args.material}-magnetic-smoothness-{profile}"
            destination = profile_graph_path(evaluation_root, dataset_name, graph_type, profile)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as target_zip:
                for info in archive.infolist():
                    name = info.filename
                    if name.split(":", 1)[0].isdigit() or name.startswith("__num_graphs__") or name.startswith("__info__:node_num_list") or name.startswith("__info__:edge_num_list") or name.startswith("__info__:structure_num") or name.startswith("__info__:all_structure_id"):
                        continue
                    target_zip.writestr(name, archive.read(name))
                target_zip.writestr("__num_graphs__.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
                for graph_index, record in enumerate(records):
                    arrays = record["source_arrays"]
                    for field in fields:
                        value = np.asarray(record["state_id"]) if field == "structure_id" else record["magmom"] if field == "magmom" else arrays[field]
                        target_zip.writestr(f"{graph_index}:{field}.npy", npy_bytes(value))
                target_zip.writestr("__info__:node_num_list.npy", npy_bytes(np.asarray([record["source_arrays"]["x"].shape[0] for record in records], dtype=np.int64)))
                target_zip.writestr("__info__:edge_num_list.npy", npy_bytes(np.asarray([record["source_arrays"]["edge_index"].shape[1] for record in records], dtype=np.int64)))
                target_zip.writestr("__info__:structure_num.npy", npy_bytes(np.asarray(len(records), dtype=np.int64)))
                target_zip.writestr("__info__:all_structure_id.npy", npy_bytes(np.asarray([str(record["state_id"]) for record in records])))
            verify_profile(destination, records, fields)
    for records in by_profile.values():
        for record in records:
            record.pop("source_arrays")
            record["magmom_sha256"] = digest(record.pop("magmom"))
    manifest = {
        "protocol_version": 5 if tangent_angles is not None else 4,
        "metric_version": "se-taylor-v1",
        "metric": metric_metadata(),
        "material": args.material,
        "runtime_id": "e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1",
        "graph_type": graph_type,
        "graph_fields": list(fields),
        "source_cache": str(source_cache),
        "validation_split": str(split_path),
        "sigma_m": sigma_m,
        "step_multipliers": list(STEP_MULTIPLIERS),
        "radial_step_multipliers": list(STEP_MULTIPLIERS),
        "tangent_angles_deg": list(tangent_angles) if tangent_angles is not None else None,
        "absolute_steps": [multiplier * sigma_m for multiplier in STEP_MULTIPLIERS],
        "zero_replicates": 3,
        "pilot": {
            "reference_model": args.pilot_reference_model,
            "window_index": args.pilot_window_index,
            "snr_threshold": 10.0,
            "minimum_reliable_points": 7,
        } if tangent_angles is not None else None,
        "structures": structures,
        "profiles": {
            profile: {
                "input_dir": str(evaluation_root / "inputs" / profile),
                "dataset_name": f"{args.material}-magnetic-smoothness-{profile}",
                "graph_path": str(profile_graph_path(evaluation_root, f"{args.material}-magnetic-smoothness-{profile}", graph_type, profile)),
                "state_count": len(records),
                "records": records,
            }
            for profile, records in by_profile.items()
        },
    }
    if tangent_steps is not None:
        manifest["tangent_step_multipliers"] = list(tangent_steps)
        manifest["tangent_absolute_steps"] = [level * sigma_m for level in tangent_steps]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
