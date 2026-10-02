# Basis Size Comparison Results

Snapshot: 2026-10-01, reconstructed from saved per-run results and run records.
Question: how absolute radial basis size affects Hamiltonian accuracy and
fixed-|m| directional smoothness. The proposed accuracy-smoothness balance is a
hypothesis, not a universal established trend.

Experiment settings: `experiment.json`; fixed run plans are saved.
Summary results: `../../results/summaries/basis-size-comparison/{CrI3,NiBr2}.{csv,json,md}`.
Plots and source tables: `../../results/summaries/basis-size-comparison/<material>/`.
Per-run formal results: `../../results/<material>/se-taylor-v1/<run_id>/`.

## Coverage And Unavailable Candidates

The default configuration is **Gaussian 128** (`basis_num = 0`). It is retained
as an explicit candidate even when its formal score is unavailable. For the
current short-budget scan:

| Candidate | Training evidence | Accuracy evidence | Formal smoothness | Interpretation |
| --- | --- | --- | --- | --- |
| CrI3 Gaussian 128 | Job 14554 ran to epoch 71, then was cancelled; checkpoint retained | Validation MAE `8.240237e-5` | unavailable | Partially run, not a completed formal evaluation |
| NiBr2 Gaussian 128 baseline | Baseline Job 13234 completed; run record and validation evidence retained, current checkpoint is missing | Validation MAE `8.216071e-5` | unavailable | Real baseline data exists, but this historical baseline uses the backbone-sweep configuration |
| NiBr2 Gaussian 128 capacity candidate | Job 14566 has no training log or output checkpoint; only a pending/unknown submission record | unavailable | unavailable | This later capacity-scan candidate is unconfirmed and is distinct from the completed baseline |

Missing metrics are unavailable, never zero, and no other checkpoint is
substituted for these candidates.

## Comparable Measurements

MAE is validation MAE from original training evidence. Residual is the arithmetic
mean Directional Taylor Residual over four structures and two tangent directions
(`se-taylor-v1`). Short budget is 44,000; long is 202,000 scheduler steps.
Materials and budgets are separate comparison groups.

| Material | Stage | Basis | MAE | Residual Mean | Formal accuracy-smoothness trade-off (Pareto front) |
| --- | --- | --- | --- | --- | --- |
| CrI3 | short | Gaussian 96 | 8.049959e-5 | 0.003236199225 | yes |
| CrI3 | short | Gaussian 160 | 8.181373e-5 | 0.002276213759 | yes |
| CrI3 | short | Bessel 12 | 8.304154e-5 | 0.002769014495 | dominated |
| CrI3 | short | Bessel 16 | 8.131116e-5 | 0.003543663208 | dominated |
| CrI3 | short | Bessel 20 | 8.335813e-5 | 0.003344574593 | dominated |
| CrI3 | long | Gaussian 160 | 4.743669e-5 | 0.002557155438 | yes |
| CrI3 | long | Bessel 16 | 4.752744e-5 | 0.003161613231 | dominated |
| NiBr2 | short | Gaussian 96 | 5.942060e-5 | 0.0008396286177 | yes |
| NiBr2 | short | Gaussian 160 | 6.681693e-5 | 0.0002969809224 | yes |
| NiBr2 | long | Gaussian 96 | 3.104780e-5 | 0.0002327675691 | yes |
| NiBr2 | long | Gaussian 160 | 3.038679e-5 | 0.0003176335808 | yes |

The inclusive MAE filter is MAE <= 1.20 times the best completed MAE in each
material/stage/budget group. Formal trade-off compares MAE and residual only.
Family trends must be interpreted within each family's absolute size range.
The reported trade-off sets compare eligible candidates across families in the
same material and budget; they do not imply equal Gaussian/Bessel basis sizes.

## Observations And Limits

- CrI3 short Gaussian 160 has a lower residual but slightly worse MAE than 96.
  These points show a tradeoff, opposite to the proposed monotonic
  more-basis-functions-improve-MAE mechanism. Bessel residuals are nonmonotonic.
- NiBr2 short Gaussian 160 also has lower residual and worse MAE than 96.
  In the long comparison, 160 has better MAE and higher residual than 96.
  This supports examining a budget-dependent balance, not declaring a universal law.
- CrI3 long Gaussian 160 dominates the measured Bessel 16 point. Only two long
  candidates are available; this does not establish a within-family basis size curve.
- Gaussian 128 is the default configuration (`basis_num = 0`) and has real
  baseline evidence in both materials. CrI3's current capacity-scan candidate
  has an incomplete checkpoint and validation evidence but no accepted formal
  score. NiBr2's historical `baseline` (Job 13234) completed with validation MAE
  `8.216071e-5`; the later capacity-scan candidate (Job 14566) has no output.
  The historical baseline uses a different backbone and is therefore not a
  drop-in replacement for the fixed-backbone capacity comparison. Missing
  metrics are unavailable, never zero.
- All three NiBr2 short Bessel candidates fail the MAE filter: MAEs
  7.652059e-5, 7.563610e-5, 7.506455e-5 exceed 7.130472e-5.
  Auxiliary response curves do not supply formal smoothness scores.
- There are 16 current short/long members and 11 accepted formal measurements.
  Historical sweep rows remain visible but are excluded from current ranking.
  Material-specific sampling differs: CrI3 fixed chord steps; NiBr2 +/-5/10/20
  degrees. Absolute residuals across materials are not directly pooled.
- Full rotation amplitude, onsite/hopping decomposition, derivative consistency,
  interpolation and PCA are auxiliary. Radial/magnitude response is diagnostic.
  No auxiliary metric enters the formal trade-off set.

## Next Scientific Work

Complete the authorized available-model evaluation and investigate Gaussian 128
coverage/evidence without substituting checkpoints. Keep short and long budgets
distinct; examine within-family trends and uncertainty before interpreting the
basis size hypothesis. Any new training requires authorization.
