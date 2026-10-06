# Short–long DTR mechanism: existing 24-model results

Sources: only the 24 current formal per-run results.csv, metrics-detail.csv and manifests. No training, inference, model creation, or modification of formal results/Pareto/HANDOFF.

## Interpretation and attribution

se-taylor-v1 is unchanged: each point is e = R/(S + 1e-12), with Frobenius norms over the six signed samples; R is the residual of the fixed-H(0) cubic Taylor fit, S is H-H0 response. Formal DTR is mean(e) over 4 structures × 2 tangent directions. It is **not** mean(R)/mean(S). Pair R/S summaries below are arithmetic means of the eight norms; pointwise values remain in the detail table.

For q = S + epsilon, the exact symmetric decomposition at each point is:

- Numerator contribution N = (R_long - R_short) × (1/q_short + 1/q_long)/2.
- Denominator contribution D = (R_short + R_long) × (1/q_long - 1/q_short)/2.
- N + D = e_long - e_short; pair contributions are the eight-point means. This averages the two possible change orders, allocates the interaction equally, and introduces no composite score.

All input CSV ratios and arithmetic means were verified to their rounding precision. Within every pair, structure identity, input hashes and tangent perturbation records match exactly. Absolute R/S/DTR values are compared within material only.

## Pair summary

Negative changes improve MAE/DTR. Percent R and S are changes of eight-point mean norms. N and D columns are each divided by short formal DTR, in percentage points, so their sum matches %ΔDTR up to CSV rounding.

| Material | Basis | ΔMAE % | ΔDTR % | ΔR % | ΔS % | N (pp) | D (pp) | DTR up /8 | R up /8 | S up /8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CrI3 | G96 | -39.78 | -11.39 | -11.40 | +0.0026 | -11.384 | -0.002 | 1 | 1 | 5 |
| CrI3 | G128 | -39.97 | +1.24 | +1.20 | +0.0152 | +1.259 | -0.015 | 5 | 5 | 7 |
| CrI3 | G160 | -42.02 | +12.34 | +12.38 | +0.0016 | +12.344 | -0.002 | 7 | 7 | 5 |
| CrI3 | B12 | -42.11 | -17.20 | -17.22 | +0.0162 | -17.186 | -0.016 | 0 | 0 | 4 |
| CrI3 | B16 | -41.55 | -10.78 | -10.76 | +0.0134 | -10.768 | -0.013 | 0 | 0 | 5 |
| CrI3 | B20 | -42.58 | +6.04 | +6.05 | +0.0030 | +6.045 | -0.003 | 6 | 6 | 5 |
| NiBr2 | G96 | -47.75 | -72.28 | -72.28 | +0.0058 | -72.274 | -0.003 | 0 | 0 | 4 |
| NiBr2 | G128 | -50.43 | +63.10 | +63.10 | +0.0036 | +63.103 | -0.005 | 8 | 8 | 4 |
| NiBr2 | G160 | -54.52 | +6.95 | +6.96 | +0.0034 | +6.954 | -0.000 | 7 | 7 | 4 |
| NiBr2 | B12 | -57.99 | -90.97 | -90.97 | +0.0109 | -90.967 | -0.004 | 0 | 0 | 5 |
| NiBr2 | B16 | -59.95 | -17.88 | -17.88 | -0.0004 | -17.879 | +0.001 | 2 | 2 | 4 |
| NiBr2 | B20 | -60.47 | -21.17 | -21.16 | +0.0152 | -21.156 | -0.013 | 0 | 0 | 6 |

## Concentration and removal sensitivity

Absolute share uses |point Δe|/sum(|Δe|), avoiding misleading shares when positive and negative changes cancel. Structure share sums the absolute changes of its two points. Leave-one-out values are diagnostics, never replacements for formal DTR. The sign-flip count includes zero if encountered. Each direction mean uses its four structures.

| Material | Basis | Largest point (abs share) | Largest structure (abs share) | Net / sum abs Δe | Point removals flipping sign /8 | Structure removals flipping sign /4 | t1 Δe | t2 Δe |
|---|---|---|---|---:|---:|---:|---:|---:|
| CrI3 | G96 | 20_7/tangent_2 (23.8%) | 20_7 (37.3%) | 0.988 | 0 | 0 | -2.812e-04 | -4.558e-04 |
| CrI3 | G128 | 32_6/tangent_2 (27.3%) | 32_6 (34.7%) | 0.125 | 2 | 2 | -2.412e-05 | +1.059e-04 |
| CrI3 | G160 | 20_7/tangent_2 (21.4%) | 20_7 (39.8%) | 0.989 | 0 | 0 | +2.193e-04 | +3.425e-04 |
| CrI3 | B12 | 74_9/tangent_2 (21.3%) | 74_9 (38.3%) | 1.000 | 0 | 0 | -5.060e-04 | -4.467e-04 |
| CrI3 | B16 | 20_7/tangent_1 (18.6%) | 20_7 (29.7%) | 1.000 | 0 | 0 | -4.077e-04 | -3.564e-04 |
| CrI3 | B20 | 84_4/tangent_2 (24.7%) | 84_4 (45.4%) | 0.806 | 0 | 0 | +1.380e-04 | +2.661e-04 |
| NiBr2 | G96 | 294/tangent_2 (16.8%) | 294 (31.3%) | 1.000 | 0 | 0 | -5.826e-04 | -6.311e-04 |
| NiBr2 | G128 | 265/tangent_2 (15.1%) | 181 (28.0%) | 1.000 | 0 | 0 | +1.491e-04 | +1.557e-04 |
| NiBr2 | G160 | 181/tangent_1 (26.1%) | 181 (41.1%) | 0.699 | 0 | 0 | +3.640e-05 | +4.901e-06 |
| NiBr2 | B12 | 256/tangent_2 (16.3%) | 256 (31.6%) | 1.000 | 0 | 0 | -4.071e-03 | -4.374e-03 |
| NiBr2 | B16 | 256/tangent_2 (28.1%) | 256 (51.8%) | 0.760 | 0 | 0 | -1.144e-04 | -1.307e-04 |
| NiBr2 | B20 | 265/tangent_1 (19.7%) | 181 (34.7%) | 1.000 | 0 | 0 | -6.473e-05 | -5.324e-05 |

## Matched accuracy (descriptive subset only)

Within each material × stage, include MAE ≤ 1.10 × its best MAE. This is an additional scientific subset, not a gate on measurement, and changes neither the 24-model formal results nor Pareto. For paired subset statements both endpoints must qualify; short and long themselves are not matched in absolute MAE.

| Material | Stage | Included | Excluded | DTR ascending within subset |
|---|---|---|---|---|
| CrI3 | short | G96, G128, G160, B12, B16, B20 | none | G160, B12, G96, G128, B20, B16 |
| CrI3 | long | G96, G128, G160, B12, B16, B20 | none | B12, G160, G96, B16, G128, B20 |
| NiBr2 | short | G96, G128 | G160, B12, B16, B20 | G128, G96 |
| NiBr2 | long | G96, G128, G160, B12, B16, B20 | none | B20, G96, G160, G128, B12, B16 |

CrI3 retains all six pairs: the observed small/larger-basis pattern is unchanged by matching. NiBr2 retains only G96 and G128 at both endpoints: G96 improves DTR, G128 worsens it, both through R with all eight points agreeing; their DTR ordering reverses from G128 < G96 at short to G96 < G128 at long. NiBr2 B12 cannot support matched-accuracy trajectory claims because its short endpoint fails the 10% subset. All six NiBr2 long models qualify.

## Scientific findings

1. **Arithmetic decoupling is in the residual, not normalization.** All 12 mean-DTR changes, including all five increases, are dominated by R changes. Denominator contributions are tiny and partly offset every DTR increase; inspect the table for their exact sizes. MAE measures prediction accuracy, whereas R measures departure from the cubic directional fit on these perturbations; improving one does not impose a decrease in the other.

2. **CrI3 G160 and B20 increases are broad; G128 is fragile.** G160 worsens in 7/8 points, B20 in 6/8. Both direction means increase and removing any one point or any one structure keeps the increase. G128 has 5 increases and 3 decreases; its +1.24% net is a cancellation of larger signed changes (net is only 12.5% of sum absolute changes): tangent_1 improves on average while tangent_2 worsens. Removing either 32_6/tangent_2 or 84_4/tangent_2 reverses the net sign; removing either whole structure 32_6 or 84_4 also reverses it. G96 improves 7/8; B12 and B16 improve 8/8. Gaussian G128 is not evidence for a uniformly worsening direction response.

3. **NiBr2 B12 short is elevated throughout the sample, not an isolated weak response.** Its eight DTR values span 0.003399–0.005936, with large R and S approximately 3.373–3.377. All points are reliable, and all eight improve at long budget; the elevated residual numerator falls by about 91%. This configuration-specific result is not a general basis law. NiBr2 G128 worsens 8/8, G160 7/8; G96 and B20 improve 8/8. B16 is heterogeneous, improving 6/8 with two worsening points on structure 181; structure 256 accounts for 51.8% of its total absolute change, but removing it does not reverse the improvement. NiBr2 G160 is direction-type skewed: tangent_1 contributes 88.1% of the net increase, although the tangent_2 mean also increases and neither one-point nor one-structure removal reverses the pair sign.

4. **Raw residual growth is not yet proof of physical directional nonlinearity.** CrI3 R is only about 1.4–2.1 times the recorded maximum zero-repeat difference norm; NiBr2 short B12 is about 1.5–2.7 times it. High response SNR means S is well resolved, not that the much smaller R is free of numerical effects. For NiBr2 B12 the mean zero-repeat norm also falls by 95.4% while R falls by 91.0%; this reinforces the need to distinguish numerical variability from a physical nonlinearity claim, without proving a causal noise explanation. Zero-repeat differences and six-sample residual norms have different aggregation and are not an error bar: do not subtract them or change DTR. Existing norms cannot separate physical higher-order response from numerical variability. Therefore these results do **not** establish that high-capacity models develop increased directional nonlinearity late in training. Single endpoints per budget also do not locate when a change occurred.

5. **A checkpoint trajectory is scientifically worthwhile, but conditional.** CrI3 G160/B20 and NiBr2 G96/G128 give contrasting, broadly supported residual trends; CrI3 G128 is useful as a mixed-point control. A future trajectory should retain per-point R, S, e and zero-repeat diagnostics and use actual checkpoints from one training run. The existing short/long endpoints are not guaranteed to be a common continued trajectory. No trajectory inference or new training is performed here.

## Artifacts

- `short_long_mechanism_pairs.csv`: 12 pairs; full precision absolute/relative changes, attribution, counts, concentration and leave-out diagnostics.
- `short_long_mechanism_directions.csv`: 96 paired rows = all 192 model-point observations, with both endpoints, their changes and zero-repeat/SNR diagnostics.
- `short_long_mechanism_matched_accuracy.csv`: 24-model subset membership for scientific comparison only.
- `short_long_mechanism_R_S_changes` and `short_long_mechanism_eight_directions`: two figures, each PNG/SVG/PDF.
- `short_long_mechanism_provenance.json`: raw source SHA256 and reproducibility details.
