#!/usr/bin/env python3
"""Read-only analysis of the completed 24 models; writes new mechanism artifacts only."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/summaries/basis-size-comparison"
PREFIX = "short_long_mechanism"
EPS = 1e-12  # Existing se-taylor-v1 implementation, not a new metric.
MATERIALS = ("CrI3", "NiBr2")
TARGETS = (("gaussian", 96), ("gaussian", 128), ("gaussian", 160),
           ("bessel", 12), ("bessel", 16), ("bessel", 20))
INPUT_HASHES = {}


def read_bytes(path):
    data = path.read_bytes()
    INPUT_HASHES[str(path)] = hashlib.sha256(data).hexdigest()
    return data


def read_csv(path):
    return list(csv.DictReader(read_bytes(path).decode().splitlines()))


def write_csv(name, rows):
    with (OUT / f"{PREFIX}_{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(family, basis):
    return family[0].upper() + str(basis)


def load(material, stage, family, basis):
    run = ("retrain-20261002-basis-gaussian-default128" if family == "gaussian" and basis == 128
           else f"capacity-scan-{family}-n{basis}") + ("-long" if stage == "long" else "")
    folder = ROOT / "results" / material / "se-taylor-v1" / run
    results = read_csv(folder / "results.csv")
    assert len(results) == 1
    raw = results[0]
    assert raw["model_id"] == run and raw["status"] == "done"
    assert raw["metric_version"] == "se-taylor-v1" and raw["basis_type"] == family
    assert int(raw["basis_num"]) == (0 if family == "gaussian" and basis == 128 else basis)
    assert int(raw["budget"]) == (44000 if stage == "short" else 202000)
    manifest = json.loads(read_bytes(folder / "manifest.json"))
    assert manifest["material"] == material and manifest["metric_version"] == "se-taylor-v1"
    assert manifest["metric"]["epsilon"] == EPS
    details = [r for r in read_csv(folder / "metrics-detail.csv") if r["model_id"] == run
               and r["partition"] == "full_canonical" and r["direction"] in ("tangent_1", "tangent_2")]
    points = {(r["structure_id"], r["direction"]): r for r in details}
    expected = {(str(s["structure_id"]), d) for s in manifest["structures"] for d in ("tangent_1", "tangent_2")}
    assert len(details) == len(points) == len(expected) == 8 and set(points) == expected
    for r in details:
        for k in ("se", "residual_norm", "response_norm", "zero_noise_norm", "snr"):
            r[k] = float(r[k])
            assert math.isfinite(r[k]) and r[k] > 0
        assert math.isclose(r["se"], r["residual_norm"] / (r["response_norm"] + EPS), rel_tol=2e-9)
    assert math.isclose(mean(r["se"] for r in details), float(raw["se_tangent"]), rel_tol=1e-9, abs_tol=1e-12)
    # Compare identical sampled structures, perturbation geometry and input hashes.
    geometry = {
        "structures": manifest["structures"],
        "perturbations": [r for r in manifest["profiles"]["perturbations"]["records"]
                          if r["direction"] in ("tangent_1", "tangent_2")],
        "steps": manifest["absolute_steps"],
        "angles": manifest.get("tangent_angles_deg"),
    }
    return dict(material=material, stage=stage, family=family, basis=basis, run_id=run,
                mae=float(raw["val_mae"]), dtr=float(raw["se_tangent"]), points=points,
                geometry=geometry, result_path=str(folder / "results.csv"),
                details_path=str(folder / "metrics-detail.csv"))


def sign(value):
    return 1 if value > 0 else -1 if value < 0 else 0


def change_fields(row, key, a, b):
    row[f"short_{key}"] = a
    row[f"long_{key}"] = b
    row[f"delta_{key}"] = b - a
    row[f"relative_delta_{key}"] = (b - a) / a


def analyze(models):
    pairs, directions, matched = [], [], []
    for material in MATERIALS:
        for stage in ("short", "long"):
            group = [m for m in models.values() if m["material"] == material and m["stage"] == stage]
            best = min(m["mae"] for m in group)
            for m in group:
                m["matched_accuracy"] = m["mae"] <= 1.10 * best
                matched.append(dict(material=material, stage=stage, basis=label(m["family"], m["basis"]),
                                    validation_mae=m["mae"], best_group_mae=best, mae_ratio_to_best=m["mae"] / best,
                                    within_10_percent=m["matched_accuracy"], dtr=m["dtr"]))
        for family, basis in TARGETS:
            a, b = (models[material, stage, family, basis] for stage in ("short", "long"))
            assert a["geometry"] == b["geometry"], f"Sampling mismatch: {material} {family} {basis}"
            row = dict(material=material, basis=label(family, basis), basis_type=family, absolute_basis_num=basis,
                       short_run_id=a["run_id"], long_run_id=b["run_id"],
                       matched_accuracy_short=a["matched_accuracy"], matched_accuracy_long=b["matched_accuracy"],
                       matched_accuracy_both=a["matched_accuracy"] and b["matched_accuracy"])
            change_fields(row, "mae", a["mae"], b["mae"])
            change_fields(row, "dtr", a["dtr"], b["dtr"])
            for key, raw in (("R_mean", "residual_norm"), ("S_mean", "response_norm"), ("zero_noise_mean", "zero_noise_norm")):
                change_fields(row, key, mean(p[raw] for p in a["points"].values()), mean(p[raw] for p in b["points"].values()))
            ds = []
            for structure, direction in sorted(a["points"]):
                x, y = (m["points"][structure, direction] for m in (a, b))
                d = dict(material=material, basis=row["basis"], basis_type=family, absolute_basis_num=basis,
                         structure_id=structure, direction=direction, short_run_id=a["run_id"], long_run_id=b["run_id"])
                for key, raw in (("R", "residual_norm"), ("S", "response_norm"), ("dtr", "se"),
                                 ("zero_noise", "zero_noise_norm"), ("snr", "snr")):
                    change_fields(d, key, x[raw], y[raw])
                # Exact symmetric two-factor attribution: average both change orders.
                q0, q1 = x["response_norm"] + EPS, y["response_norm"] + EPS
                d["numerator_contribution"] = .5 * (y["residual_norm"] - x["residual_norm"]) * (1 / q0 + 1 / q1)
                d["denominator_contribution"] = .5 * (x["residual_norm"] + y["residual_norm"]) * (1 / q1 - 1 / q0)
                d["counterfactual_long_R_short_S_dtr"] = y["residual_norm"] / q0
                d["counterfactual_short_R_long_S_dtr"] = x["residual_norm"] / q1
                d["attribution_rounding_difference"] = d["delta_dtr"] - d["numerator_contribution"] - d["denominator_contribution"]
                assert abs(d["attribution_rounding_difference"]) < 3e-11
                d["delta_dtr_mean_contribution"] = d["delta_dtr"] / 8
                d["short_R_to_zero_noise"] = x["residual_norm"] / x["zero_noise_norm"]
                d["long_R_to_zero_noise"] = y["residual_norm"] / y["zero_noise_norm"]
                d["short_reliable"], d["long_reliable"] = x["reliable"], y["reliable"]
                ds.append(d)
            directions.extend(ds)
            for key in ("dtr", "R", "S"):
                for name, s in (("increased", 1), ("decreased", -1), ("unchanged", 0)):
                    row[f"{key}_{name}_count"] = sum(sign(d[f"delta_{key}"]) == s for d in ds)
                row[f"median_relative_delta_{key}"] = median(d[f"relative_delta_{key}"] for d in ds)
            row["max_abs_relative_delta_S"] = max(abs(d["relative_delta_S"]) for d in ds)
            for key in ("numerator_contribution", "denominator_contribution", "attribution_rounding_difference"):
                row[key] = mean(d[key] for d in ds)
            row["delta_dtr_detail_mean"] = mean(d["delta_dtr"] for d in ds)
            assert math.isclose(row["delta_dtr_detail_mean"], row["delta_dtr"], abs_tol=2e-12)
            row["numerator_fraction_of_net_delta"] = row["numerator_contribution"] / row["delta_dtr"]
            row["denominator_fraction_of_net_delta"] = row["denominator_contribution"] / row["delta_dtr"]
            row["arithmetic_driver"] = "residual numerator" if abs(row["numerator_contribution"]) > abs(row["denominator_contribution"]) else "response denominator"
            abs_sum = sum(abs(d["delta_dtr"]) for d in ds)
            row["net_to_absolute_delta_ratio"] = abs(sum(d["delta_dtr"] for d in ds)) / abs_sum
            largest = max(ds, key=lambda d: abs(d["delta_dtr"]))
            row["largest_point"] = largest["structure_id"] + "/" + largest["direction"]
            row["largest_point_abs_delta_share"] = abs(largest["delta_dtr"]) / abs_sum
            row["largest_point_signed_share_of_net"] = largest["delta_dtr"] / sum(d["delta_dtr"] for d in ds)
            sums = {s: sum(d["delta_dtr"] for d in ds if d["structure_id"] == s) for s in {d["structure_id"] for d in ds}}
            structure_abs = {s: sum(abs(d["delta_dtr"]) for d in ds if d["structure_id"] == s) for s in sums}
            top_structure = max(structure_abs, key=structure_abs.get)
            row["largest_structure"] = top_structure
            row["largest_structure_abs_delta_share"] = structure_abs[top_structure] / abs_sum
            for direction in ("tangent_1", "tangent_2"):
                row[f"{direction}_mean_delta_dtr"] = mean(d["delta_dtr"] for d in ds if d["direction"] == direction)
                row[f"{direction}_abs_delta_share"] = sum(abs(d["delta_dtr"]) for d in ds if d["direction"] == direction) / abs_sum
                row[f"{direction}_signed_share_of_net"] = sum(d["delta_dtr"] for d in ds if d["direction"] == direction) / sum(d["delta_dtr"] for d in ds)
            loo_point = [mean(o["delta_dtr"] for o in ds if o is not d) for d in ds]
            structures = sorted(sums)
            loo_structure = [mean(d["delta_dtr"] for d in ds if d["structure_id"] != s) for s in structures]
            for name, vals in (("point", loo_point), ("structure", loo_structure)):
                row[f"leave_one_{name}_out_min_delta_dtr"] = min(vals)
                row[f"leave_one_{name}_out_max_delta_dtr"] = max(vals)
                row[f"leave_one_{name}_out_sign_reversal_count"] = sum(sign(v) != sign(row["delta_dtr"]) for v in vals)
            row["point_removals_reversing_sign"] = ";".join(d["structure_id"] + "/" + d["direction"] for d, v in zip(ds, loo_point) if sign(v) != sign(row["delta_dtr"]))
            row["structure_removals_reversing_sign"] = ";".join(s for s, v in zip(structures, loo_structure) if sign(v) != sign(row["delta_dtr"]))
            for stage, model in (("short", a), ("long", b)):
                es = [p["se"] for p in model["points"].values()]
                row[f"{stage}_median_dtr"] = median(es)
                row[f"{stage}_dtr_min"] = min(es)
                row[f"{stage}_dtr_max"] = max(es)
                row[f"{stage}_max_point_share_of_dtr_sum"] = max(es) / sum(es)
                row[f"{stage}_min_snr"] = min(p["snr"] for p in model["points"].values())
                row[f"{stage}_unreliable_count"] = sum(p["reliable"] != "true" for p in model["points"].values())
                ratios = [p["residual_norm"] / p["zero_noise_norm"] for p in model["points"].values()]
                row[f"{stage}_R_to_zero_noise_min"], row[f"{stage}_R_to_zero_noise_max"] = min(ratios), max(ratios)
            pairs.append(row)
    return pairs, directions, matched


def figures(pairs, directions):
    files = []
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, material in zip(axes, MATERIALS):
        rows = [r for r in pairs if r["material"] == material]
        x = np.arange(6)
        ax.bar(x - .18, [100 * r["relative_delta_R_mean"] for r in rows], width=.36, label="Residual R", color="#0072B2")
        ax.bar(x + .18, [100 * r["relative_delta_S_mean"] for r in rows], width=.36, label="Response S", color="#D55E00")
        for i, r in enumerate(rows):
            ax.annotate(f"{100*r['relative_delta_S_mean']:+.3f}%", (i + .18, 0), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8, color="#9D4000")
        ax.set_xticks(x, [r["basis"] for r in rows])
        ax.axhline(0, color="black", lw=.7)
        ax.set_title(material)
        ax.set_ylabel("Change of 8-point mean norm (%)")
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    fig.suptitle("Short to long: residual changes; response scale stays nearly fixed")
    for ext in ("png", "svg", "pdf"):
        path = OUT / f"{PREFIX}_R_S_changes.{ext}"
        fig.savefig(path)
        files.append(str(path))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    for ax, material in zip(axes, MATERIALS):
        keys = sorted({(d["structure_id"], d["direction"]) for d in directions if d["material"] == material})
        data = np.array([[100 * next(d["relative_delta_dtr"] for d in directions
                                    if d["material"] == material and d["basis"] == label(f, b)
                                    and (d["structure_id"], d["direction"]) == key)
                          for key in keys] for f, b in TARGETS])
        vmax = float(np.max(np.abs(data)))
        im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(6):
            for j in range(8):
                ax.text(j, i, f"{data[i,j]:+.0f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(data[i,j]) > .60 * vmax else "black")
        ax.set_xticks(range(8), [f"{s}\n{d.replace('tangent_', 't')}" for s, d in keys])
        rows = [r for r in pairs if r["material"] == material]
        ax.set_yticks(range(6), [f"{r['basis']} ({r['dtr_increased_count']}/8 up)" for r in rows])
        ax.set_title(material + " (material-specific color scale)")
        fig.colorbar(im, ax=ax, label="Pointwise DTR change (%)", shrink=.8)
    fig.suptitle("Eight matched structure/direction points: blue improves, red worsens")
    for ext in ("png", "svg", "pdf"):
        path = OUT / f"{PREFIX}_eight_directions.{ext}"
        fig.savefig(path)
        files.append(str(path))
    plt.close(fig)
    return files


def report(pairs, directions, matched):
    lines = ["# Short–long DTR mechanism: existing 24-model results", "",
             "Sources: only the 24 current formal per-run results.csv, metrics-detail.csv and manifests. "
             "No training, inference, model creation, or modification of formal results/Pareto/HANDOFF.", "",
             "## Interpretation and attribution", "",
             "se-taylor-v1 is unchanged: each point is e = R/(S + 1e-12), with Frobenius norms over "
             "the six signed samples; R is the residual of the fixed-H(0) cubic Taylor fit, S is H-H0 response. "
             "Formal DTR is mean(e) over 4 structures × 2 tangent directions. It is **not** mean(R)/mean(S). "
             "Pair R/S summaries below are arithmetic means of the eight norms; pointwise values remain in the detail table.", "",
             "For q = S + epsilon, the exact symmetric decomposition at each point is:", "",
             "- Numerator contribution N = (R_long - R_short) × (1/q_short + 1/q_long)/2.",
             "- Denominator contribution D = (R_short + R_long) × (1/q_long - 1/q_short)/2.",
             "- N + D = e_long - e_short; pair contributions are the eight-point means. "
             "This averages the two possible change orders, allocates the interaction equally, and introduces no composite score.", "",
             "All input CSV ratios and arithmetic means were verified to their rounding precision. "
             "Within every pair, structure identity, input hashes and tangent perturbation records match exactly. "
             "Absolute R/S/DTR values are compared within material only.", "",
             "## Pair summary", "",
             "Negative changes improve MAE/DTR. Percent R and S are changes of eight-point mean norms. "
             "N and D columns are each divided by short formal DTR, in percentage points, so their sum matches %ΔDTR up to CSV rounding.", "",
             "| Material | Basis | ΔMAE % | ΔDTR % | ΔR % | ΔS % | N (pp) | D (pp) | DTR up /8 | R up /8 | S up /8 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pairs:
        lines.append(f"| {r['material']} | {r['basis']} | {100*r['relative_delta_mae']:+.2f} | {100*r['relative_delta_dtr']:+.2f} | {100*r['relative_delta_R_mean']:+.2f} | {100*r['relative_delta_S_mean']:+.4f} | {100*r['numerator_contribution']/r['short_dtr']:+.3f} | {100*r['denominator_contribution']/r['short_dtr']:+.3f} | {r['dtr_increased_count']} | {r['R_increased_count']} | {r['S_increased_count']} |")
    lines += ["", "## Concentration and removal sensitivity", "",
              "Absolute share uses |point Δe|/sum(|Δe|), avoiding misleading shares when positive and negative changes cancel. "
              "Structure share sums the absolute changes of its two points. Leave-one-out values are diagnostics, never replacements for formal DTR. "
              "The sign-flip count includes zero if encountered. Each direction mean uses its four structures.", "",
              "| Material | Basis | Largest point (abs share) | Largest structure (abs share) | Net / sum abs Δe | Point removals flipping sign /8 | Structure removals flipping sign /4 | t1 Δe | t2 Δe |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in pairs:
        lines.append(f"| {r['material']} | {r['basis']} | {r['largest_point']} ({100*r['largest_point_abs_delta_share']:.1f}%) | {r['largest_structure']} ({100*r['largest_structure_abs_delta_share']:.1f}%) | {r['net_to_absolute_delta_ratio']:.3f} | {r['leave_one_point_out_sign_reversal_count']} | {r['leave_one_structure_out_sign_reversal_count']} | {r['tangent_1_mean_delta_dtr']:+.3e} | {r['tangent_2_mean_delta_dtr']:+.3e} |")
    lines += ["", "## Matched accuracy (descriptive subset only)", "",
              "Within each material × stage, include MAE ≤ 1.10 × its best MAE. "
              "This is an additional scientific subset, not a gate on measurement, and changes neither the 24-model formal results nor Pareto. "
              "For paired subset statements both endpoints must qualify; short and long themselves are not matched in absolute MAE.", "",
              "| Material | Stage | Included | Excluded | DTR ascending within subset |",
              "|---|---|---|---|---|"]
    for material in MATERIALS:
        for stage in ("short", "long"):
            g = [r for r in matched if r["material"] == material and r["stage"] == stage]
            order = ', '.join(r['basis'] for r in sorted(g, key=lambda r: r['dtr']) if r['within_10_percent'])
            lines.append(f"| {material} | {stage} | {', '.join(r['basis'] for r in g if r['within_10_percent'])} | {', '.join(r['basis'] for r in g if not r['within_10_percent']) or 'none'} | {order} |")
    lines += ["", "CrI3 retains all six pairs: the observed small/larger-basis pattern is unchanged by matching. "
              "NiBr2 retains only G96 and G128 at both endpoints: G96 improves DTR, G128 worsens it, "
              "both through R with all eight points agreeing; their DTR ordering reverses from G128 < G96 "
              "at short to G96 < G128 at long. NiBr2 B12 cannot support matched-accuracy trajectory claims "
              "because its short endpoint fails the 10% subset. All six NiBr2 long models qualify.", "",
              "## Scientific findings", "",
              "1. **Arithmetic decoupling is in the residual, not normalization.** All 12 mean-DTR changes, "
              "including all five increases, are dominated by R changes. Denominator contributions are tiny and "
              "partly offset every DTR increase; inspect the table for their exact sizes. MAE measures prediction "
              "accuracy, whereas R measures departure from the cubic directional fit on these perturbations; "
              "improving one does not impose a decrease in the other.", "",
              "2. **CrI3 G160 and B20 increases are broad; G128 is fragile.** G160 worsens in 7/8 points, "
              "B20 in 6/8. Both direction means increase and removing any one point or any one structure "
              "keeps the increase. G128 has 5 increases and 3 decreases; its +1.24% net is a cancellation "
              "of larger signed changes (net is only 12.5% of sum absolute changes): tangent_1 improves "
              "on average while tangent_2 worsens. Removing either 32_6/tangent_2 or 84_4/tangent_2 "
              "reverses the net sign; removing either whole structure 32_6 or 84_4 also reverses it. G96 improves 7/8; "
              "B12 and B16 improve 8/8. Gaussian G128 is not evidence for a uniformly worsening direction response.", "",
              "3. **NiBr2 B12 short is elevated throughout the sample, not an isolated weak response.** "
              "Its eight DTR values span 0.003399–0.005936, with large R and S approximately 3.373–3.377. "
              "All points are reliable, and all eight improve at long budget; the elevated residual numerator "
              "falls by about 91%. This configuration-specific result is not a general basis law. "
              "NiBr2 G128 worsens 8/8, G160 7/8; G96 and B20 improve 8/8. "
              "B16 is heterogeneous, improving 6/8 with two worsening points on structure 181; "
              "structure 256 accounts for 51.8% of its total absolute change, but removing it does not "
              "reverse the improvement. NiBr2 G160 is direction-type skewed: tangent_1 contributes "
              "88.1% of the net increase, although the tangent_2 mean also increases and neither one-point "
              "nor one-structure removal reverses the pair sign.", "",
              "4. **Raw residual growth is not yet proof of physical directional nonlinearity.** "
              "CrI3 R is only about 1.4–2.1 times the recorded maximum zero-repeat difference norm; "
              "NiBr2 short B12 is about 1.5–2.7 times it. High response SNR means S is well resolved, "
              "not that the much smaller R is free of numerical effects. For NiBr2 B12 the mean "
              "zero-repeat norm also falls by 95.4% while R falls by 91.0%; this reinforces the need "
              "to distinguish numerical variability from a physical nonlinearity claim, without proving "
              "a causal noise explanation. Zero-repeat differences and "
              "six-sample residual norms have different aggregation and are not an error bar: do not subtract "
              "them or change DTR. Existing norms cannot separate physical higher-order response from "
              "numerical variability. Therefore these results do **not** establish that high-capacity models "
              "develop increased directional nonlinearity late in training. Single endpoints per budget "
              "also do not locate when a change occurred.", "",
              "5. **A checkpoint trajectory is scientifically worthwhile, but conditional.** "
              "CrI3 G160/B20 and NiBr2 G96/G128 give contrasting, broadly supported residual trends; "
              "CrI3 G128 is useful as a mixed-point control. A future trajectory should retain per-point "
              "R, S, e and zero-repeat diagnostics and use actual checkpoints from one training run. "
              "The existing short/long endpoints are not guaranteed to be a common continued trajectory. "
              "No trajectory inference or new training is performed here.", "",
              "## Artifacts", "",
              f"- `{PREFIX}_pairs.csv`: 12 pairs; full precision absolute/relative changes, attribution, counts, concentration and leave-out diagnostics.",
              f"- `{PREFIX}_directions.csv`: 96 paired rows = all 192 model-point observations, with both endpoints, their changes and zero-repeat/SNR diagnostics.",
              f"- `{PREFIX}_matched_accuracy.csv`: 24-model subset membership for scientific comparison only.",
              f"- `{PREFIX}_R_S_changes` and `{PREFIX}_eight_directions`: two figures, each PNG/SVG/PDF.",
              f"- `{PREFIX}_provenance.json`: raw source SHA256 and reproducibility details."]
    (OUT / f"{PREFIX}.md").write_text("\n".join(lines) + "\n")


def main():
    # Protect existing authoritative outputs and the current handoff too.
    protected = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir()
                 if p.is_file() and not p.name.startswith(PREFIX)}
    handoff = ROOT / "HANDOFF.md"
    protected[str(handoff)] = hashlib.sha256(handoff.read_bytes()).hexdigest()
    models = {(m, s, f, b): load(m, s, f, b) for m in MATERIALS for s in ("short", "long") for f, b in TARGETS}
    pairs, directions, matched = analyze(models)
    assert len(models) == 24 and len(pairs) == 12 and len(directions) == 96 and len(matched) == 24
    write_csv("pairs", pairs)
    write_csv("directions", directions)
    write_csv("matched_accuracy", matched)
    files = figures(pairs, directions)
    report(pairs, directions, matched)
    for path, digest in {**protected, **INPUT_HASHES}.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f"Unexpected input mutation: {path}"
    provenance = dict(metric_version="se-taylor-v1", epsilon=EPS, models=24, pairs=12,
                      paired_direction_rows=96, model_point_observations=192,
                      aggregation="formal DTR = mean of 8 pointwise R/(S+epsilon); norm summaries are mean norms",
                      attribution="exact symmetric average of both numerator/denominator change orders",
                      matched_accuracy="within material x stage: MAE <= 1.10 * best; paired comparisons require both endpoints",
                      source_sha256=INPUT_HASHES, protected_existing_file_sha256=protected,
                      figures=files, source_script=str(Path(__file__).resolve()))
    (OUT / f"{PREFIX}_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for r in pairs:
        print(r["material"], r["basis"], "DTR up", r["dtr_increased_count"],
              "R up", r["R_increased_count"], "N fraction", round(r["numerator_fraction_of_net_delta"], 5),
              "point/structure sign flips", r["leave_one_point_out_sign_reversal_count"], r["leave_one_structure_out_sign_reversal_count"])
    print("Verified 24 models, 12 pairs, 192 observations; original data, summaries and HANDOFF unchanged.")


if __name__ == "__main__":
    main()
