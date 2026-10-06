#!/usr/bin/env python3
"""Evaluate only the isolated CrI3 G160 run using the existing streaming scorer."""

import argparse
import copy
import csv
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from common.paths import file_sha256, input_path
from evaluation.smoothness import infer, score

FORMAL_ID = "capacity-scan-gaussian-n160-long"
RUN = ROOT / "runs/CrI3/runs-v3" / (FORMAL_ID + "-trajectory")
SOURCE = ROOT / "results/CrI3/se-taylor-v1" / FORMAL_ID
OUT = ROOT / "results/summaries/basis-size-comparison/cri3-g160-trajectory"
PYTHON = Path("/share/lws/environments/deeph-xlafix/bin/python")
DEEPh = PYTHON.parent / "deeph"


def write_json(path, value):
    score.atomic_json(path, value)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def checkpoint_step(directory):
    import jax
    import numpy as np
    import orbax.checkpoint as ocp

    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    with ocp.PyTreeCheckpointer() as reader:
        metadata = reader.metadata(directory.resolve())
        metadata = metadata.item_metadata if hasattr(metadata, "item_metadata") else metadata
        metadata = metadata.tree if hasattr(metadata, "tree") else metadata
        args = jax.tree_util.tree_map(
            lambda v: ocp.ArrayRestoreArgs(sharding=sharding)
            if hasattr(v, "shape") else ocp.RestoreArgs(), metadata)
        tree = reader.restore(directory.resolve(), restore_args=args)
    counters = {jax.tree_util.keystr(path): int(np.asarray(value))
                for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]
                if "count" in jax.tree_util.keystr(path) and np.asarray(value).ndim == 0}
    # Scheduler and optimizer branch counters must describe the same update count.
    if not counters or len(set(counters.values())) != 1:
        raise RuntimeError(f"Ambiguous optimizer step counters: {counters}")
    return {"step": next(iter(counters.values())), "counters": counters}


def configuration_check():
    base = tomllib.loads((RUN.parent / FORMAL_ID / "config.toml").read_text())
    value = tomllib.loads((RUN / "config.toml").read_text())
    graph = RUN / "inputs/graph"
    assert graph.resolve() == (ROOT / "code/CrI3/graph").resolve()
    value["data"]["inputs_dir"] = base["data"]["inputs_dir"]
    value["data"]["outputs_dir"] = base["data"]["outputs_dir"]
    value["process"]["train"]["checkpoint"] = base["process"]["train"]["checkpoint"]
    assert value == base, "Training configuration drift"


def prepare_manifest(destination):
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    assert manifest["metric_version"] == "se-taylor-v1"
    assert manifest["metric"]["epsilon"] == 1e-12
    assert len(manifest["structures"]) == 4
    bindings = json.loads((SOURCE / "canonical-metadata.json").read_text())["input_bindings"]
    hashes = {}
    for profile in ("zero", "perturbations"):
        graph = input_path(bindings[profile]["path"])
        assert file_sha256(graph) == bindings[profile]["sha256"]
        metadata = manifest["profiles"][profile]
        metadata["graph_path"] = str(graph)
        metadata["input_dir"] = str(graph.parent.parent)
        infer.preflight_profile(manifest, "CrI3", profile)
        hashes[profile] = file_sha256(graph)
    if destination:
        write_json(destination / "manifest.json", manifest)
        write_json(destination / "input-provenance.json", hashes)
    return manifest


def checkpoint_inventory(execution):
    model = execution / "model"
    log = (execution / "deepx.log").read_text()
    if not re.search(r"\[test\] Use-Best-Epoch", log):
        raise RuntimeError("Selected training execution has not completed")
    history = {int(e): float(v) for e, v in re.findall(
        r"Epoch\s+(\d+).*?Val-Loss\s+([0-9.eE+-]+)", log)}
    old_split = RUN.parent / FORMAL_ID / "outputs/2026-09-30_11-54-00/dataset_split.json"
    assert file_sha256(execution / "dataset_split.json") == file_sha256(old_split)
    saved = []
    for mode in ("latest", "best"):
        params = model / "params" / f"{mode}.pytree"
        for path in params.glob("epoch_*"):
            match = re.fullmatch(r"epoch_(\d+)", path.name)
            if match and (model / "states" / f"{mode}.pytree" / path.name / "default/_METADATA").is_file():
                epoch = int(match[1])
                saved.append({"epoch": epoch, "mode": mode, "validation_mae": history[epoch]})
    periodic = sorted((p for p in saved if p["mode"] == "latest"), key=lambda p: p["epoch"])
    if len(periodic) < 4:
        raise RuntimeError(f"Too few retained periodic checkpoints: {periodic}")
    # Four interior samples and the last retained state; best is only used if it is final.
    selected = periodic[:4]
    final = [p for p in saved if p["epoch"] == max(history)]
    selected.append(next((p for p in final if p["mode"] == "latest"), final[0] if final else periodic[-1]))
    assert len({p["epoch"] for p in selected}) == 5
    for point in selected:
        state = model / "states" / f"{point['mode']}.pytree" / f"epoch_{point['epoch']}" / "default"
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        result = subprocess.run([str(PYTHON), str(Path(__file__).resolve()), "step", str(state)],
                                env=env, capture_output=True, text=True, check=True)
        point.update(json.loads(result.stdout.strip().splitlines()[-1]))
        point.update(model_path=str(model), execution=str(execution))
    assert all(b["step"] > a["step"] for a, b in zip(selected, selected[1:]))
    write_json(OUT / "checkpoint-inventory.json", {"saved": saved, "selected": selected,
               "last_logged_epoch": max(history), "last_selected_is_final": selected[-1]["epoch"] == max(history)})
    return selected


def inference_config(root, manifest, point, sid, profile, model_id):
    import tomli_w

    directory = root / "jobs" / model_id / profile / f"structure-{sid}"
    source = Path(manifest["profiles"][profile]["graph_path"])
    graph = directory / "inputs/graph" / source.name
    selected = infer.structure_records(manifest, profile, sid)
    if not graph.exists():
        infer.slice_graph_cache(source, graph, [i for i, _ in selected], [r["state_id"] for _, r in selected])
    infer.preflight_profile(infer.structure_manifest(manifest, profile, sid, graph), "CrI3", profile)
    output = root / "jobs" / model_id / profile / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads(infer.config_text("CrI3", FORMAL_ID, profile, output, Path(point["model_path"]),
                         inputs_dir=graph.parent.parent, dataset=manifest["profiles"][profile]["dataset_name"]))
    config["model"]["load_model_type"] = point["mode"]
    config["model"]["load_model_epoch"] = point["epoch"]
    path = directory / "config.toml"
    path.write_text(tomli_w.dumps(config))
    return path


def evaluate_point(point):
    model_id = f"cri3-g160-trajectory-epoch-{point['epoch']}"
    root = OUT / "checkpoints" / model_id
    manifest = prepare_manifest(root)
    os.environ["SMOOTHNESS_EVALUATION_ROOT"] = str(root)
    os.environ["SMOOTHNESS_SKIP_ACCURACY_GATE"] = "1"
    # Adapt only this process's metadata lookup to an exact checkpoint MAE.
    original_metadata = score.run_metadata
    score.run_metadata = lambda material, run_id: {
        "run_id": model_id, "basis_type": "gaussian", "basis_num": "160", "budget": "202000",
        "val_mae": str(point["validation_mae"]), "runtime_id": "deeph-xlafix", "num_blocks": "5"}
    try:
        state = score.load_streaming_state(root, model_id, manifest)
        for structure in manifest["structures"]:
            sid = str(structure["structure_id"])
            if sid in state["processed_structures"]:
                continue
            paths = {}
            for profile in ("zero", "perturbations"):
                path = inference_config(root, manifest, point, sid, profile, model_id)
                paths[profile] = path
                expected = {r["state_id"] for _, r in infer.structure_records(manifest, profile, sid)}
                found = set(score.prediction_index(root, model_id, profile)) & expected
                if found != expected:
                    subprocess.run([str(DEEPh), "infer", "--dry-run", str(path)], check=True)
                    with (path.parent / "inference.log").open("a") as log:
                        subprocess.run([str(DEEPh), "infer", str(path)], check=True, stdout=log, stderr=subprocess.STDOUT)
                if profile == "zero":
                    score.evaluate_zero_structure(root, manifest, model_id, sid)
            score.accumulate_structure(root, manifest, model_id, sid)
            for profile, path in paths.items():
                ids = [r["state_id"] for _, r in infer.structure_records(manifest, profile, sid)]
                score.cleanup_structure_outputs(root, model_id, profile, ids)
                infer.cleanup_structure_cache(path.parent)
            state = score.load_streaming_state(root, model_id, manifest)
        score.finalize_streaming("CrI3", model_id)
    finally:
        score.run_metadata = original_metadata
    rows = [r for r in read_csv(root / "metrics-detail.csv") if r["partition"] == "full_canonical"
            and r["direction"] in ("tangent_1", "tangent_2")]
    assert len(rows) == 8
    assert {(r["structure_id"], r["direction"]) for r in rows} == {
        (str(s["structure_id"]), d) for s in manifest["structures"] for d in ("tangent_1", "tangent_2")}
    details = []
    for r in rows:
        values = dict(zip(("R", "S", "DTR", "zero_repeat", "SNR"),
                          [float(r[k]) for k in ("residual_norm", "response_norm", "se", "zero_noise_norm", "snr")]))
        assert all(math.isfinite(v) and v >= 0 for v in values.values())
        assert math.isclose(values["DTR"], values["R"] / (values["S"] + 1e-12), rel_tol=2e-9)
        details.append({"step": point["step"], "epoch": point["epoch"], "mode": point["mode"],
                        "validation_mae": point["validation_mae"], "structure_id": r["structure_id"],
                        "direction": r["direction"], **values})
    result = read_csv(root / "results.csv")[0]
    summary = {"step": point["step"], "epoch": point["epoch"], "mode": point["mode"],
               "validation_mae": point["validation_mae"], "model_path": point["model_path"],
               "metric_version": "se-taylor-v1", "directions": 8}
    summary.update({k: mean(r[k] for r in details) for k in ("R", "S", "DTR", "zero_repeat", "SNR")})
    assert math.isclose(summary["DTR"], float(result["se_tangent"]), rel_tol=2e-9)
    write_json(root / "checkpoint.json", {**point, "summary": summary})
    return summary, details


def summarize(summaries, details):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    score.atomic_csv(OUT / "checkpoint-summary.csv", list(summaries[0]), summaries)
    score.atomic_csv(OUT / "structure-direction-details.csv", list(details[0]), details)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    steps = [r["step"] for r in summaries]
    axes[0].plot(steps, [r["validation_mae"] for r in summaries], "o-", color="#0072B2")
    axes[0].set_ylabel("Validation MAE")
    for key, color in (("R", "#D55E00"), ("DTR", "#009E73")):
        axes[1].plot(steps, [r[key] / summaries[0][key] for r in summaries], "o-", color=color, label=key)
    axes[1].set_ylabel("R / DTR relative to first checkpoint")
    for key, color in (("S", "#0072B2"), ("zero_repeat", "#CC79A7")):
        first = summaries[0][key]
        if first > 0:
            axes[2].plot(steps, [r[key] / first for r in summaries], "o-", color=color, label=key)
    axes[2].set_ylabel("S / zero-repeat relative to first checkpoint")
    for ax in axes:
        ax.set_xlabel("Training step (optimizer count)")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.suptitle("CrI3 Gaussian 160: one training execution")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"trajectory.{ext}", dpi=180)
    plt.close(fig)
    transitions = []
    for a, b in zip(summaries, summaries[1:]):
        earlier = {(r["structure_id"], r["direction"]): r for r in details if r["step"] == a["step"]}
        later = [r for r in details if r["step"] == b["step"]]
        transitions.append({"from_step": a["step"], "to_step": b["step"],
            "MAE_decreases_R_increases": b["validation_mae"] < a["validation_mae"] and b["R"] > a["R"],
            "MAE_decreases_DTR_increases": b["validation_mae"] < a["validation_mae"] and b["DTR"] > a["DTR"],
            **{f"{k}_relative_change": b[k] / a[k] - 1 if a[k] else None
               for k in ("validation_mae", "R", "S", "DTR", "zero_repeat")},
            **{f"{k}_increasing_directions": sum(r[k] > earlier[r["structure_id"], r["direction"]][k] for r in later)
               for k in ("R", "DTR", "S", "zero_repeat")}})
    write_json(OUT / "transitions.json", transitions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "run", "step"))
    parser.add_argument("path", nargs="?")
    args = parser.parse_args()
    if args.command == "step":
        print(json.dumps(checkpoint_step(Path(args.path))))
        return
    configuration_check()
    prepare_manifest(None)
    if args.command == "preflight":
        print("CrI3 G160 configuration and formal input hashes verified")
        return
    execution = Path(args.path).resolve()
    assert execution.parent == RUN / "outputs", "Only this isolated training execution is allowed"
    points = checkpoint_inventory(execution)
    summaries, details = [], []
    for point in points:
        write_json(OUT / "status.json", {"status": "running", "checkpoint_epoch": point["epoch"]})
        summary, rows = evaluate_point(point)
        summaries.append(summary)
        details.extend(rows)
        score.atomic_csv(OUT / "checkpoint-summary.csv", list(summaries[0]), summaries)
        score.atomic_csv(OUT / "structure-direction-details.csv", list(details[0]), details)
    summarize(summaries, details)
    write_json(OUT / "status.json", {"status": "complete", "checkpoints": len(points), "execution": str(execution)})


if __name__ == "__main__":
    main()
