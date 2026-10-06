#!/usr/bin/env python3
"""Inventory only the five requested configurations, without loading or changing models."""

import csv
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results/summaries/basis-size-comparison"
OUT = SUMMARY / "trajectory"
TARGETS = (("CrI3", "G160"), ("CrI3", "B20"), ("NiBr2", "G96"),
           ("NiBr2", "G128"), ("CrI3", "G128"))
SOURCE_HASHES = {}
EPOCH_PATTERN = re.compile(r"epoch_(\d+)$")
LOG_PATTERN = re.compile(r"\[train\] Epoch (\d+) .*?Train-Loss ([0-9.eE+-]+) .*?Val-Loss ([0-9.eE+-]+)")


def read(path):
    data = path.read_bytes()
    SOURCE_HASHES[str(path)] = hashlib.sha256(data).hexdigest()
    return data.decode()


def csv_rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_epochs(model):
    records = {}
    for kind in ("params", "states"):
        entries = {}
        for path in sorted(model.glob(f"{kind}/*/epoch_*")):
            match = EPOCH_PATTERN.fullmatch(path.name)
            if match and path.is_dir():
                # Require committed checkpoints rather than partial Orbax directories.
                metadata = path / "_CHECKPOINT_METADATA"
                if metadata.is_file() and (path / "default/_METADATA").is_file():
                    value = json.loads(read(metadata))
                    assert value.get("commit_timestamp_nsecs") is not None
                    entries[path.parent.name, int(match[1])] = str(path)
        records[kind] = entries
    pairs = sorted(set(records["params"]) & set(records["states"]))
    return records, pairs


def inspect_run(row, registry):
    material, run_id = row["material"], row["run_id"]
    output = Path(row["training_log_path"]).parent
    run = Path(row["training_config_path"]).parent
    model = output / "model"
    key = material + "/" + run_id
    identities = registry["aliases"].get(key, [])
    assert len(identities) == 1, f"Ambiguous model binding: {key}"
    binding = registry["models"][identities[0]]
    assert binding["status"] == "verified"
    locations = {model, ROOT / "checkpoints" / material / run_id / "model",
                 Path(binding["model_path"]), *run.glob("outputs/*/model")}
    locations.update(Path(p) for p in binding.get("aliases", []))
    locations.add(ROOT / "tmp/runtime-models" / material / f"{run_id}-model")
    provenance = ROOT / "checkpoints" / material / run_id / "provenance.json"
    if provenance.is_file():
        value = json.loads(read(provenance))
        for entry in (value.get("original", {}), value.get("preserved", {})):
            if entry.get("model_path"):
                locations.add(Path(entry["model_path"]))
    records, pairs = paired_epochs(model)
    epoch = int(binding["checkpoint_epoch"])
    assert ("best.pytree", epoch) in pairs
    cfg = tomllib.loads(read(model / "train.toml"))
    assert cfg["process"]["train"]["continued"]["enable"] is False
    best_cfg = cfg["process"]["train"]["checkpoint"]
    inventory = []
    for path in sorted(locations):
        r, p = paired_epochs(path)
        pcfg = tomllib.loads(read(path / "train.toml")) if (path / "train.toml").is_file() else {}
        inventory.append(dict(material=material, basis=row["basis_type"][0].upper() + row["absolute_basis_num"],
                              stage=row["stage"], run_id=run_id, model_path=str(path), exists=path.is_dir(),
                              is_selected_training_execution=path == model,
                              same_run_retained_copy=path != model and path not in set(run.glob("outputs/*/model")),
                              params_checkpoints=";".join(f"{k}/{e}" for k, e in r["params"]),
                              states_checkpoints=";".join(f"{k}/{e}" for k, e in r["states"]),
                              committed_paired_checkpoints=";".join(f"{k}/{e}" for k, e in p),
                              paired_count_at_location=len(p),
                              save_policy=json.dumps(pcfg.get("process", {}).get("train", {}).get("checkpoint", {}), sort_keys=True)))
        # Copies of the selected execution must not hide intermediate epochs.
        if path != model and path.is_dir() and path not in set(run.glob("outputs/*/model")):
            assert set(p).issubset(set(pairs)), f"Additional checkpoint in retained copy: {path}"
        if path in set(run.glob("outputs/*/model")) and path != model:
            assert not p, f"Another execution has checkpoints requiring separate inspection: {path}"
    text = read(output / "deepx.log")
    history = [dict(material=material, basis=row["basis_type"][0].upper() + row["absolute_basis_num"],
                    stage=row["stage"], run_id=run_id, training_execution=output.name,
                    epoch=int(m[1]), train_mae=float(m[2]), validation_mae=float(m[3]),
                    checkpoint_available_in_this_execution=("best.pytree", int(m[1])) in pairs,
                    source_log=str(output / "deepx.log")) for m in LOG_PATTERN.finditer(text)]
    assert history and len({h["epoch"] for h in history}) == len(history)
    assert [h["epoch"] for h in history] == sorted(h["epoch"] for h in history)
    test_epoch = re.findall(r"Use-Best-Epoch (\d+)", text)
    assert test_epoch and int(test_epoch[-1]) == epoch
    best_log = next(h for h in history if h["epoch"] == epoch)
    assert math.isclose(best_log["validation_mae"], float(row["validation_mae"]), rel_tol=1e-9)
    summary = dict(material=material, basis=history[0]["basis"], stage=row["stage"], run_id=run_id,
                   selected_training_execution=output.name, selected_model_path=str(model),
                   retained_unique_checkpoint_count=len(pairs), retained_epochs=";".join(str(e) for _, e in pairs),
                   best_checkpoint_epoch=epoch, last_logged_epoch=history[-1]["epoch"],
                   checkpoint_best=best_cfg["best"], checkpoint_latest=best_cfg["latest"],
                   checkpoint_latest_interval=best_cfg["latest_interval"], checkpoint_latest_num=best_cfg["latest_num"],
                   first_logged_validation_mae=history[0]["validation_mae"],
                   last_logged_validation_mae=history[-1]["validation_mae"],
                   checkpoint_validation_mae=best_log["validation_mae"],
                   mae_increasing_transitions=sum(b["validation_mae"] > a["validation_mae"] for a, b in zip(history, history[1:])),
                   mae_decreasing_transitions=sum(b["validation_mae"] < a["validation_mae"] for a, b in zip(history, history[1:])),
                   trajectory_status="unavailable_single_retained_checkpoint" if len(pairs) < 2 else "checkpoints_available",
                   missing_evidence="Earlier checkpoints from the same training execution; R/S/DTR/zero-repeat before the retained best epoch")
    return summary, inventory, history, epoch, model


def endpoint_tables(row, epoch, model):
    path = Path(row["result_path"])
    raw = csv_rows(path)
    assert len(raw) == 1
    raw = raw[0]
    assert raw["model_id"] == row["run_id"] and raw["status"] == "done" and raw["metric_version"] == "se-taylor-v1"
    assert math.isclose(float(raw["val_mae"]), float(row["validation_mae"]), rel_tol=1e-9)
    manifest = json.loads(read(path.parent / "manifest.json"))
    expected = {(str(s["structure_id"]), d) for s in manifest["structures"] for d in ("tangent_1", "tangent_2")}
    rows = [d for d in csv_rows(path.parent / "metrics-detail.csv") if d["model_id"] == row["run_id"]
            and d["partition"] == "full_canonical" and d["direction"] in ("tangent_1", "tangent_2")]
    assert len(rows) == len(expected) == 8 and {(d["structure_id"], d["direction"]) for d in rows} == expected
    assert math.isclose(mean(float(d["se"]) for d in rows), float(raw["se_tangent"]), rel_tol=1e-9, abs_tol=1e-12)
    eps = float(manifest["metric"]["epsilon"])
    assert eps == 1e-12
    common = dict(material=row["material"], basis=row["basis_type"][0].upper() + row["absolute_basis_num"],
                  run_id=row["run_id"], training_execution=model.parent.name, checkpoint_epoch=epoch,
                  checkpoint_step="", step_status="not_read_from_optimizer_state; epoch is verified",
                  metric_version="se-taylor-v1", epsilon=eps, checkpoint_model_path=str(model),
                  measurement_source="existing formal long endpoint; not a newly measured trajectory",
                  source_results=str(path), source_details=str(path.parent / "metrics-detail.csv"))
    details = []
    for d in sorted(rows, key=lambda d: (d["structure_id"], d["direction"])):
        R, S, e, z, snr = [float(d[k]) for k in ("residual_norm", "response_norm", "se", "zero_noise_norm", "snr")]
        assert all(math.isfinite(x) and x > 0 for x in (R, S, e, z, snr))
        assert math.isclose(e, R / (S + eps), rel_tol=2e-9)
        details.append({**common, "structure_id": d["structure_id"], "direction": d["direction"],
                        "validation_mae": float(raw["val_mae"]), "R": R, "S": S, "dtr": e,
                        "zero_repeat_difference_norm": z, "snr": snr, "reliable": d["reliable"],
                        "R_to_zero_repeat": R / z})
    summary = {**common, "validation_mae": float(raw["val_mae"]), "direction_count": 8,
               "R_mean": mean(d["R"] for d in details), "S_mean": mean(d["S"] for d in details),
               "dtr_mean": float(raw["se_tangent"]), "dtr_mean_from_details": mean(d["dtr"] for d in details),
               "zero_repeat_difference_mean_over_directions": mean(d["zero_repeat_difference_norm"] for d in details),
               "snr_mean": mean(d["snr"] for d in details), "snr_min": min(d["snr"] for d in details),
               "R_to_zero_repeat_min": min(d["R_to_zero_repeat"] for d in details),
               "R_to_zero_repeat_max": max(d["R_to_zero_repeat"] for d in details)}
    return summary, details


def plot_history(histories, runs):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, (material, basis) in zip(axes.flat, TARGETS):
        history = [h for h in histories if (h["material"], h["basis"]) == (material, basis)]
        row = next(r for r in runs if (r["material"], r["basis"]) == (material, basis) and r["stage"] == "long")
        ax.plot([h["epoch"] for h in history], [h["validation_mae"] for h in history], color="#0072B2", lw=1.4)
        ax.scatter([row["best_checkpoint_epoch"]], [row["checkpoint_validation_mae"]], color="#B32952", marker="D", s=28, zorder=4)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch within selected long execution")
        ax.set_ylabel("Validation MAE (log scale)")
        ax.set_title(f"{material} {basis}: only epoch {row['best_checkpoint_epoch']} retained", fontsize=10)
        ax.grid(alpha=.2)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(.05, .9, "Blue: original validation log\nDiamond: sole retained checkpoint\n\nR(t), DTR(t), zero-repeat(t): unavailable\n\nNo intermediate weights survive in inspected\nrun outputs or recorded retained copies.\nNo MAE-residual reversal can be located.\n\nIndependent short models are excluded\nfrom these long-run curves.", va="top", fontsize=10, linespacing=1.6)
    fig.suptitle("Checkpoint availability: MAE histories exist; residual trajectories do not", fontsize=13)
    paths = []
    for ext in ("png", "svg", "pdf"):
        path = OUT / f"mae_history_checkpoint_availability.{ext}"
        fig.savefig(path, dpi=180)
        paths.append(str(path))
    plt.close(fig)
    return paths


def write_report(runs):
    lines = ["# Basis Size Comparison: checkpoint trajectory availability", "",
             "**No analyzable checkpoint trajectory is available for any of the five requested configurations.** "
             "Each selected long execution contains only one committed paired params/states checkpoint. "
             "The corresponding independent short executions also retain one checkpoint each. "
             "No inference, training or model creation was performed. Per-object trajectory analysis stops here.", "",
             "## Retained checkpoints", "",
             "| Configuration | Short execution best epoch | Long execution best epoch | Last long logged epoch | Same-execution intermediate checkpoints |",
             "|---|---:|---:|---:|---|"]
    for material, basis in TARGETS:
        short, long = (next(r for r in runs if (r["material"], r["basis"], r["stage"]) == (material, basis, stage)) for stage in ("short", "long"))
        lines.append(f"| {material} {basis} | {short['best_checkpoint_epoch']} | {long['best_checkpoint_epoch']} | {long['last_logged_epoch']} | none found |")
    lines += ["", "All selected model train.toml files record `best=true`, `latest=false`, "
              "`latest_interval=100`, `latest_num=10`. The latter two settings do not enable periodic "
              "checkpoint saving when latest=false. Directory inventory establishes that only the retained "
              "best epoch is present; it does not imply that every historical best checkpoint was preserved.", "",
              "The audit inspects only these five configurations' actual short/long output directories, "
              "formal checkpoint paths, registered aliases, provenance-recorded preserved copies, and "
              "existing runtime model adapters. Other attempted executions under these same run directories "
              "have no committed params/states checkpoint. Copies of the same epoch do not count as extra "
              "trajectory points. Historical sweeps and unrelated runs are not searched.", "",
              "CrI3 G128 long retained best epoch 337; training logs extend to epoch 338. Thus its "
              "formal endpoint is the best saved checkpoint, not necessarily the final optimization state. "
              "The other four selected long best epochs coincide with their last logged epochs. "
              "No optimizer step is inferred from epoch or the scheduler's 202,000-step budget; "
              "the tables use verified epochs and leave checkpoint_step empty.", "",
              "## What can be recovered", "",
              "The existing long-run validation logs supply MAE(t). They show a broad decline with local "
              "increases, rather than universally strict monotonic decrease. Exact transition counts and "
              "epoch values are recorded below and in the raw history table. These log entries are not "
              "additional checkpoints and cannot recover R/S/DTR or zero-repeat at those epochs.", "",
              "| Configuration | Logged long epochs | MAE increases | MAE decreases | First logged MAE | Last logged MAE |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in runs:
        if r["stage"] == "long":
            lines.append(f"| {r['material']} {r['basis']} | {r['last_logged_epoch']} | {r['mae_increasing_transitions']} | {r['mae_decreasing_transitions']} | {r['first_logged_validation_mae']:.6e} | {r['last_logged_validation_mae']:.6e} |")
    lines += ["", "checkpoint_summary.csv and structure_direction_details.csv contain **only the five existing "
              "formal long endpoint measurements**, bound to retained epochs through the verified model registry, "
              "matching checkpoint directory, Use-Best-Epoch test record and epoch-specific validation MAE. "
              "They are not new trajectory measurements. DTR remains the mean of eight pointwise R/(S+1e-12) "
              "ratios, not mean(R)/mean(S). R and S means are descriptive summaries of the eight norms. "
              "Zero-repeat is the existing maximum zero-repeat difference norm per structure, repeated for "
              "its two directions; the eight-point mean is therefore a four-structure mean, not eight "
              "independent noise observations. No noise subtraction or corrected metric is introduced.", "",
              "One MAE-history/checkpoint-availability figure is provided. A core MAE-versus-R evolution "
              "figure and R/DTR/zero-repeat curves cannot be drawn from a single saved epoch without inventing "
              "temporal observations or connecting independent training runs, so they are not generated.", "",
              "## Answers to the research questions", "",
              "1. No trajectory has demonstrated MAE continuing downward while R/DTR reverses upward: "
              "all five trajectories are unavailable. This is missing evidence, not evidence of no reversal.",
              "2. The onset of a reversal cannot be dated, even approximately. An independent short endpoint "
              "at a different budget is not an observation at the corresponding epoch of the long execution.",
              "3. Temporal consistency across the eight directions cannot be assessed. Endpoint comparisons "
              "retain their previous meaning: CrI3 G160/B20 worsen in 7/8 and 6/8 points, NiBr2 G96 "
              "improves 8/8 and G128 worsens 8/8; CrI3 G128 is mixed and removal-sensitive.",
              "4. Zero-repeat temporal synchronization cannot be assessed or ruled out with one retained "
              "epoch. The endpoint R/zero-repeat scale concern remains; high response SNR alone does not "
              "resolve the much smaller residual's numerical contribution.",
              "5. The five configurations still provide a clear contrast between independent short/long "
              "endpoints, but no same-run temporal contrast has been established.",
              "6. The evidence supports measured residual growth for the worsening endpoint pairs, "
              "not late-training directional Taylor consistency degradation or physical high-order nonlinearity.",
              "7. Minimum next evidence: recover earlier checkpoints from the **same selected execution**, "
              "if an external backup exists. To demonstrate a fall followed by a rise requires at least "
              "three temporal points: an earlier point, a candidate minimum, and the retained late endpoint; "
              "the 8-point R/S/DTR/zero-repeat measurements must share the current geometry. Start with "
              "CrI3 G160, then NiBr2 G96 for a direct contrast. No recovery or new training is authorized "
              "or performed here. If no such backup exists, these trajectories cannot be reconstructed "
              "without a separately authorized new training run that retains intermediate checkpoints.", "",
              "## Files", "",
              "- run_checkpoint_summary.csv: ten actual short/long executions, availability and save policy.",
              "- checkpoint_inventory.csv: each explicitly inspected model location and committed paired epochs.",
              "- checkpoint_summary.csv: five long endpoint observations only.",
              "- structure_direction_details.csv: forty long endpoint direction observations only.",
              "- validation_mae_history.csv: all available log epochs from the five selected long executions.",
              "- mae_history_checkpoint_availability.png/svg/pdf: one figure, explicitly showing missing residual trajectories.",
              "- provenance.json: source hashes, verified registry bindings and preserved existing artifact hashes.", "",
              "Existing 24-model results, mechanism analysis, Pareto, se-taylor-v1, model payloads and HANDOFF "
              "are unchanged. No training or inference job was submitted."]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def main():
    # Only new files inside the trajectory subdirectory may be written.
    protected = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in SUMMARY.iterdir() if p.is_file()}
    protected[str(ROOT / "HANDOFF.md")] = hashlib.sha256((ROOT / "HANDOFF.md").read_bytes()).hexdigest()
    registry = json.loads(read(ROOT / "control/mappings/models.json"))
    summaries = {m: csv_rows(SUMMARY / f"{m}.csv") for m in ("CrI3", "NiBr2")}
    # Also protect the raw formal 24-point matrix, not just the five targets.
    for rows in summaries.values():
        for row in rows:
            folder = Path(row["result_path"]).parent
            for name in ("results.csv", "metrics-detail.csv", "zero-consistency.csv", "manifest.json"):
                path = folder / name
                if path.is_file():
                    protected[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    runs, inventory, histories, endpoints, details, bindings = [], [], [], [], [], []
    for material, basis in TARGETS:
        for stage in ("short", "long"):
            row = next(r for r in summaries[material] if r["stage"] == stage
                       and r["basis_type"][0].upper() + r["absolute_basis_num"] == basis)
            summary, locations, history, epoch, model = inspect_run(row, registry)
            runs.append(summary)
            inventory.extend(locations)
            # This audit reports a missing trajectory, rather than silently starting evaluation.
            assert summary["retained_unique_checkpoint_count"] == 1
            if stage == "long":
                histories.extend(history)
                endpoint, ds = endpoint_tables(row, epoch, model)
                endpoints.append(endpoint)
                details.extend(ds)
            identity = registry["aliases"][material + "/" + row["run_id"]][0]
            binding = registry["models"][identity]
            bindings.append(dict(material=material, basis=basis, stage=stage, model_identity=identity,
                                 epoch=epoch, model_path=binding["model_path"],
                                 registered_checkpoint_sha256=binding["checkpoint_sha256"],
                                 hash_status="existing registry value; payloads not rehashed or loaded"))
    assert len(runs) == 10 and len(endpoints) == 5 and len(details) == 40
    OUT.mkdir(exist_ok=True)
    write_csv("run_checkpoint_summary.csv", runs)
    write_csv("checkpoint_inventory.csv", inventory)
    write_csv("checkpoint_summary.csv", endpoints)
    write_csv("structure_direction_details.csv", details)
    write_csv("validation_mae_history.csv", histories)
    figures = plot_history(histories, runs)
    write_report(runs)
    for path, digest in {**protected, **SOURCE_HASHES}.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f"Unexpected input change: {path}"
    value = dict(status="no_same_execution_trajectory_available", requested_configurations=5,
                 long_trajectories_available=0, inspected_training_executions=10,
                 existing_long_endpoint_observations=5, existing_direction_observations=40,
                 validation_history_rows=len(histories), checkpoint_inventory_rows=len(inventory),
                 source_sha256=SOURCE_HASHES, protected_existing_file_sha256=protected,
                 checkpoint_bindings=bindings, figures=figures,
                 source_script=str(Path(__file__).resolve()), training_submitted=False, inference_submitted=False)
    (OUT / "provenance.json").write_text(json.dumps(value, indent=2) + "\n")
    for r in runs:
        print(r["material"], r["basis"], r["stage"], "retained", r["retained_epochs"],
              "last logged", r["last_logged_epoch"], "MAE increasing/decreasing transitions",
              r["mae_increasing_transitions"], r["mae_decreasing_transitions"])
    print(f"No trajectories available. Wrote 5 reused long checkpoints, 40 endpoint points, {len(histories)} MAE log rows.")
    print("All protected formal results, summaries and HANDOFF hashes remain unchanged. No training/inference performed.")


if __name__ == "__main__":
    main()
