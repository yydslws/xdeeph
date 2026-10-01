"""Preserve surviving checkpoints and restore deleted inputs from frozen arrays."""

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import itertools
import os
import zipfile
from pathlib import Path

import numpy as np

import evaluation.v3_gated_evaluation as c


def hardlink(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    if target.exists():
        if c.file_digest(target) != c.file_digest(source):
            raise RuntimeError(f"Existing preserved file differs: {target}")
    else:
        os.link(source, target)


def original_moment(value, target, expected, inputs):
    result = value.copy()
    if inputs.digest(result) == expected:
        return result
    choices = []
    # Spherical serialization can round one ULP or wrap phi; accept only the frozen hash.
    for field in (1, 2, 3):
        seeds = [value[target, field]]
        if field == 3:
            seeds += [value[target, field] + 360, value[target, field] - 360, 0, 90, 180, 270, 360]
        values = set()
        for seed in seeds:
            center = value.dtype.type(seed)
            values.add(float(center))
            lower = upper = center
            for _ in range(8):
                lower = np.nextafter(lower, value.dtype.type(-np.inf))
                upper = np.nextafter(upper, value.dtype.type(np.inf))
                values.update((float(lower), float(upper)))
        choices.append(sorted(values, key=lambda v: abs(v - float(value[target, field]))))
    for candidate in itertools.product(*choices):
        result[target, 1:] = candidate
        if inputs.digest(result) == expected:
            return result
    raise RuntimeError("Cannot recover the exact frozen zero magnetic state")


def restore_formal(record, frozen):
    inputs = c.load_module("recovery_inputs", c.TOOLS / "inputs.py")
    source = c.model_root(record)
    formal = c.read_json(source / "formal/manifest.json")
    directional = c.read_json(source / "directional/manifest.json")
    if c.input_signature(directional) != record["input_signatures"]["directional"]:
        raise RuntimeError("Frozen recovery source changed")
    fields = inputs.graph_fields(formal["graph_type"])
    full = directional["profiles"]["full_rotation"]
    by_profile = {p: [] for p in c.PROFILES["formal"]}
    with zipfile.ZipFile(full["graph_path"]) as archive:
        for structure in formal["structures"]:
            sid = structure["structure_id"]
            index = next(j for j, r in enumerate(full["records"]) if r["structure_id"] == sid and r["angle_deg"] == 0)
            arrays = {field: inputs.npy(archive, f"{index}:{field}.npy") for field in fields}
            arrays["structure_id"] = np.asarray(sid)
            for field, expected in structure["invariant_hashes"].items():
                if inputs.digest(arrays[field]) != expected:
                    raise RuntimeError(f"Frozen structural field changed: {sid}/{field}")
            target = structure["target_magnetic_atom"]
            expected = next(r["magmom_sha256"] for r in formal["profiles"]["zero"]["records"] if r["source_id"] == sid)
            arrays["magmom"] = original_moment(arrays["magmom"], target, expected, inputs)
            angles = tuple(formal["tangent_angles_deg"]) if formal.get("tangent_angles_deg") else None
            states = inputs.profile_states(arrays["magmom"], target, sid, formal["sigma_m"], angles)
            for state in states:
                state["source_arrays"] = arrays
                by_profile[state["profile"]].append(state)
        graphs = {}
        for profile, records in by_profile.items():
            expected = formal["profiles"][profile]["records"]
            if [r["state_id"] for r in records] != [r["state_id"] for r in expected]:
                raise RuntimeError("Recovered state ordering differs from the frozen manifest")
            if any(inputs.digest(r["magmom"]) != old["magmom_sha256"] for r, old in zip(records, expected)):
                raise RuntimeError("Recovered magnetic state differs from the frozen manifest")
            destination = c.CAMPAIGN / record["material"] / "inputs-formal-preserved" / profile / Path(formal["profiles"][profile]["graph_path"]).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                with zipfile.ZipFile(destination) as previous:
                    for j, r in enumerate(records):
                        for field in fields:
                            expected_value = np.asarray(r["state_id"]) if field == "structure_id" else r["magmom"] if field == "magmom" else r["source_arrays"][field]
                            if not np.array_equal(inputs.npy(previous, f"{j}:{field}.npy"), expected_value):
                                raise RuntimeError("Existing recovered graph differs from frozen arrays")
                graphs[profile] = destination
                continue
            temporary = destination.with_suffix(".npz.tmp")
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as output:
                for info in archive.infolist():
                    name = info.filename
                    if name.split(":", 1)[0].isdigit() or name.startswith(("__num_graphs__", "__info__:node_num_list", "__info__:edge_num_list", "__info__:structure_num", "__info__:all_structure_id")):
                        continue
                    output.writestr(name, archive.read(name))
                output.writestr("__num_graphs__.npy", inputs.npy_bytes(np.asarray(len(records), dtype=np.int64)))
                for j, r in enumerate(records):
                    for field in fields:
                        value = np.asarray(r["state_id"]) if field == "structure_id" else r["magmom"] if field == "magmom" else r["source_arrays"][field]
                        output.writestr(f"{j}:{field}.npy", inputs.npy_bytes(value))
                for name, values in (("node_num_list", [r["source_arrays"]["x"].shape[0] for r in records]),
                                     ("edge_num_list", [r["source_arrays"]["edge_index"].shape[1] for r in records]),
                                     ("structure_num", len(records)), ("all_structure_id", [r["state_id"] for r in records])):
                    output.writestr(f"__info__:{name}.npy", inputs.npy_bytes(np.asarray(values, dtype=None if name == "all_structure_id" else np.int64)))
            temporary.replace(destination)
            graphs[profile] = destination
    return graphs


def recover():
    frozen = c.plan()
    inputs = {material: restore_formal(next(r for r in frozen["records"] if r["material"] == material), frozen)
              for material in ("CrI3", "NiBr2")}
    bindings = c.read_json(c.CAMPAIGN / "checkpoint-bindings.json", {})
    missing = []
    for record in frozen["records"]:
        root = c.model_root(record)
        original = Path(record["model_path"])
        destination = c.PROJECT / "runs/checkpoints-v3" / record["material"] / record["model_id"]
        recovered_copy = False
        if not original.exists() and record["material"] == "NiBr2":
            compatible = root / "formal/source-compatible" / (record["model_id"] + "-model")
            if compatible.is_dir():
                for file in compatible.rglob("*"):
                    if file.is_file() and file.name != "train.toml":
                        hardlink(file, destination / "model" / file.relative_to(compatible))
                config = destination / "model/train.toml"
                if not config.exists():
                    config.write_text((compatible / "train.toml").read_text().replace("vr_focus_size = 256\n", "", 1))
                original = destination / "model"
                recovered_copy = True
        try:
            actual = c.checkpoint_digest(original, record["checkpoint_epoch"])
        except (ValueError, FileNotFoundError) as error:
            missing.append({"index": record["index"], "model_id": record["model_id"], "reason": str(error)})
            status = c.read_json(root / "status.json", {"stages": {}})
            status.update(status="unavailable", availability_reason="checkpoint_deleted_after_freeze", updated_at=c.now())
            c.write_json(root / "status.json", status)
            continue
        if actual != record["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed: {record['model_id']}")
        for kind in ("params", "states"):
            directory = original / kind / "best.pytree" / f"epoch_{record['checkpoint_epoch']}"
            for file in directory.rglob("*"):
                if file.is_file():
                    hardlink(file, destination / "model" / file.relative_to(original))
        for name in ("train.toml", "variables.json"):
            hardlink(original / name, destination / "model" / name)
        split = Path(record["split_path"])
        if not split.exists():
            split = next((Path(b["split_path"]) for b in bindings.values() if c.file_digest(Path(b["split_path"])) == record["split_sha256"]), None)
        if split is None or c.file_digest(split) != record["split_sha256"]:
            raise RuntimeError(f"Frozen dataset split unavailable: {record['model_id']}")
        hardlink(split, destination / "dataset_split.json")
        log = Path(record["mae_source"])
        evidence = {}
        if log.exists():
            if c.file_digest(log) != record["mae_source_sha256"]:
                raise RuntimeError(f"Frozen evidence changed: {log}")
            hardlink(log, destination / "deepx.log")
            evidence["mae_source"] = str(destination / "deepx.log")
        elif recovered_copy:
            path = destination / "frozen-mae-evidence.json"
            c.write_json(path, c.frozen_mae_evidence(record, frozen))
            evidence.update(mae_evidence_path=str(path), mae_evidence_sha256=c.file_digest(path),
                            mae_source_status="original_log_deleted_frozen_values_preserved")
        else:
            raise RuntimeError(f"MAE source unavailable: {log}")
        if c.checkpoint_digest(destination / "model", record["checkpoint_epoch"]) != actual:
            raise RuntimeError("Preserved checkpoint differs")
        bindings[record["model_id"]] = {"checkpoint_sha256": actual, "model_path": str(destination / "model"),
                                      "split_path": str(destination / "dataset_split.json"), **evidence}
        c.write_json(destination / "provenance.json", {"original": record, "preserved": bindings[record["model_id"]]})
        for kind in c.PROFILES:
            manifest = c.read_json(root / kind / "manifest.json")
            for profile in c.PROFILES[kind]:
                path = Path(manifest["profiles"][profile]["graph_path"])
                source = inputs[record["material"]][profile] if kind == "formal" else path.resolve()
                hardlink(source, path)
                outputs = root / kind / "jobs" / record["model_id"] / profile / "outputs"
                if outputs.is_symlink() and not outputs.exists():
                    outputs.unlink()
            if kind == "formal":
                c.write_json(root / kind / "input-recovery.json", {"plan_sha256": frozen["plan_sha256"],
                             "frozen_input_signature": record["input_signatures"][kind],
                             "restored_input_signature": c.input_signature(manifest),
                             "verification": "all_structural_fields_and_magnetic_states_exact",
                             "source_directional_signature": record["input_signatures"]["directional"], "recovered_at": c.now()})
        print("preserved", record["index"], record["model_id"], flush=True)
        status = c.read_json(root / "status.json", {})
        if status.get("status") == "completed" and not all(c.outputs_complete(root / kind, record["model_id"], profile) for kind, profiles in c.PROFILES.items() for profile in profiles):
            status.update(status="pending", availability_reason="historical_predictions_deleted_after_scoring", updated_at=c.now())
            c.write_json(root / "status.json", status)
        if status.get("status") == "unavailable":
            status.update(status="pending", updated_at=c.now())
            status.pop("availability_reason", None)
            c.write_json(root / "status.json", status)
    c.write_json(c.CAMPAIGN / "checkpoint-bindings.json", bindings)
    c.write_json(c.CAMPAIGN / "recovery.json", {"plan_sha256": frozen["plan_sha256"], "preserved": len(bindings),
                 "missing_checkpoints": missing, "inputs": "168 magnetic states and all structural fields verified by frozen hashes",
                 "reason": "User confirmed deletion of historical evaluation directories", "updated_at": c.now()})
    c.report()


if __name__ == "__main__":
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(c.PROJECT / "tmp")
    os.environ["MPLCONFIGDIR"] = str(c.PROJECT / "tmp/v3-gated-evaluation/mpl")
    os.environ["XDG_CACHE_HOME"] = str(c.PROJECT / "tmp/v3-gated-evaluation/cache")
    recover()
