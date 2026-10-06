# Basis Size Comparison Results

Snapshot: 2026-10-06. Rebuilt exclusively from current formal per-run
`results/<material>/se-taylor-v1/<run_id>/results.csv` files.

**24/24 complete**: every current target has completed-training log evidence,
validation MAE, Directional Taylor Residual (DTR), `status=done`, and
`metric_version=se-taylor-v1`. Training configs match material, basis and budget;
per-run MAE matches best logged validation MAE. Each DTR has exactly eight unique
structure/direction residuals and their arithmetic mean matches `se_tangent`
within CSV rounding precision. The integrity table records evidence paths and
result-file SHA256 hashes.

Gaussian 128 is encoded as `basis_num=0` in DeepH; scientific tables use
`absolute_basis_num=128`. The accepted G128 runs are the completed
`retrain-20261002-basis-gaussian-default128` short/long pair, not the incomplete
original candidate or historical backbone baseline. Historical large-basis
sweeps and nested older `gated-20261001` evaluations are excluded.

## Formal Comparison

The primary response is fixed-|m| magnetic direction response. Formal DTR is the
arithmetic mean of eight residuals (four validation structures, two tangent
directions each). MAE is validation MAE. Each comparison group is strictly
material x stage x budget: short 44,000; long 202,000. The inclusive gate is
MAE <= 1.20 x best MAE among the group's six current candidates. Only candidates
passing this freshly calculated gate enter the two-objective Pareto comparison
(lower MAE and lower DTR mean are better). No legacy gate field is reused.

| Material | Stage | Best MAE basis | Best validation MAE | 20% gate threshold | Pareto candidates |
|---|---|---|---:|---:|---|
| CrI3 | short | G96 | 8.049959e-5 | 9.6599508e-5 | G96, G160 |
| CrI3 | long | G160 | 4.743669e-5 | 5.6924028e-5 | G160, B12 |
| NiBr2 | short | G96 | 5.942060e-5 | 7.130472e-5 | G96, G128 |
| NiBr2 | long | B20 | 2.967590e-5 | 3.561108e-5 | B20 |

G = Gaussian, B = Bessel. NiBr2 short B12/B16/B20 fail the gate; all other current
candidates pass. Gate-failed candidates retain valid DTR measurements but do not
enter the formal frontier. Gaussian and Bessel use different count scales, so
matching numeric counts would not imply matched capacity.

## Within-Family Curves

| Material | Stage | Family and basis sequence | MAE trend | DTR trend | Best MAE | Best DTR |
|---|---|---|---|---|---:|---:|
| CrI3 | short | Gaussian 96 -> 128 -> 160 | rises then falls (reversal) | rises then falls (reversal) | 96 | 160 |
| CrI3 | long | Gaussian 96 -> 128 -> 160 | rises then falls (reversal) | rises then falls (reversal) | 160 | 160 |
| CrI3 | short | Bessel 12 -> 16 -> 20 | falls then rises (U-shape) | rises then falls (reversal) | 16 | 12 |
| CrI3 | long | Bessel 12 -> 16 -> 20 | falls then rises (U-shape) | increases monotonically | 16 | 12 |
| NiBr2 | short | Gaussian 96 -> 128 -> 160 | increases monotonically | falls then rises (U-shape) | 96 | 128 |
| NiBr2 | long | Gaussian 96 -> 128 -> 160 | rises then falls (reversal) | rises then falls (reversal) | 160 | 96 |
| NiBr2 | short | Bessel 12 -> 16 -> 20 | decreases monotonically | decreases monotonically | 20 | 20 |
| NiBr2 | long | Bessel 12 -> 16 -> 20 | decreases monotonically | rises then falls (reversal) | 20 | 20 |

These 24 points do **not** support a universal monotonic basis-size law. Larger
basis does not consistently improve MAE or consistently worsen directional
smoothness. NiBr2 Bessel MAE improves with size at both budgets, but this local
trend cannot be generalized to Gaussian or CrI3. Several curves reverse at the
middle point; a three-point curve describes the measured grid, not a fitted law.

## Accuracy Versus Smoothness

CrI3 short G96 has the best MAE while G160 has the lowest DTR; neither dominates
the other. At long budget the frontier contains G160 (better MAE) and B12 (lower
DTR). NiBr2 short G96 and G128 show the analogous tradeoff. NiBr2 long B20 has
both the lowest MAE and the lowest DTR and dominates all five other candidates.
Thus a tradeoff exists in some groups, but it is not inevitable in every group.

## Short To Long Paired Analysis

For each configuration, delta = long - short; relative delta = delta / short.
All 12 pairs improve MAE. CrI3 improvements are 39.776% to 42.582%; NiBr2
improvements are 47.749% to 60.466%. DTR does not respond uniformly: seven pairs
improve both objectives, five improve MAE while worsening DTR.

| Material | Basis | Relative delta MAE | Relative delta DTR | Outcome |
|---|---|---:|---:|---|
| CrI3 | G96 | -39.776% | -11.386% | both improve |
| CrI3 | G128 | -39.966% | +1.244% | MAE improves, DTR worsens |
| CrI3 | G160 | -42.019% | +12.342% | MAE improves, DTR worsens |
| CrI3 | B12 | -42.108% | -17.202% | both improve |
| CrI3 | B16 | -41.549% | -10.781% | both improve |
| CrI3 | B20 | -42.582% | +6.041% | MAE improves, DTR worsens |
| NiBr2 | G96 | -47.749% | -72.277% | both improve |
| NiBr2 | G128 | -50.434% | +63.098% | MAE improves, DTR worsens |
| NiBr2 | G160 | -54.522% | +6.954% | MAE improves, DTR worsens |
| NiBr2 | B12 | -57.992% | -90.971% | both improve |
| NiBr2 | B16 | -59.953% | -17.878% | both improve |
| NiBr2 | B20 | -60.466% | -21.169% | both improve |

Absolute deltas and full-precision ratios are in `short_to_long.csv/json`;
material Markdown summaries include both absolute and relative changes.

There is a clear descriptive capacity x training-budget interaction in this
grid: Gaussian best-MAE basis changes from 96 to 160 for both materials;
NiBr2 short G128 minimizes Gaussian DTR but long G96 does; NiBr2 Bessel DTR is
monotonic only at short budget. G128 improves MAE but increases DTR in both
materials. Pareto sets also change with material and budget. This is evidence
of budget-dependent response, not a statistical interaction estimate: one
realization per configuration and four sampled structures do not establish
seed-level uncertainty or universality. These are comparisons of the completed
short and long runs, not claims about a common checkpoint continued for every pair.

Material-specific perturbation sampling differs (CrI3 fixed chord steps;
NiBr2 +/-5/10/20 degrees). DTR values are interpreted within each material;
cross-material magnitudes are not pooled. Radial/magnitude response does not
enter the primary analysis or any frontier.

## Files And Reproducibility

- Formal tables: `../../results/summaries/basis-size-comparison/{CrI3,NiBr2}.{csv,json,md}`.
- Integrity evidence: `integrity.csv/json` in the same summary directory.
- Analysis tables: `within_family_trends.csv/json`, `short_to_long.csv/json`.
- Figures: `mae_vs_basis`, `dtr_vs_basis`, `mae_vs_dtr_pareto`, and
  `short_to_long_arrows`, each as PNG, SVG and PDF in the summary directory.
  `figure-manifest.json` identifies the current authoritative set.
- Rebuild: `/share/lws/environments/deeph/bin/python code/tools/rebuild_basis_summary.py`.
- Existing material figure subdirectories are historical artifacts retained
  unchanged; they are excluded from this current analysis.
- Historical raw results and historical records are retained unchanged.

No new training or DTR job was submitted. No dataset/split/seed or DeepH/JAX/XLA
environment was changed.
