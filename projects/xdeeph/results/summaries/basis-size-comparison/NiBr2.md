# NiBr2 Basis Size Comparison

Snapshot: 2026-10-06T19:41:10+08:00. 12/12 complete.
Source: formal per-run results only; status=done, metric=se-taylor-v1.
Training config/log and 8 directional residuals verified. Gaussian 128 is encoded as basis_num=0.
Gate is MAE <= 1.20 * group best; groups are material x stage x budget.
Lower validation MAE and lower fixed-|m| DTR mean are preferred.

| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate pass | Pareto status | Run |
|---|---|---:|---:|---:|---|---|---|
| short | gaussian | 96 | 5.94206e-05 | 0.0008396286177 | True | pareto | `capacity-scan-gaussian-n96` |
| short | gaussian | 128 | 6.370027e-05 | 0.000241534325 | True | pareto | `retrain-20261002-basis-gaussian-default128` |
| short | gaussian | 160 | 6.681693e-05 | 0.0002969809224 | True | dominated | `capacity-scan-gaussian-n160` |
| short | bessel | 12 | 7.652059e-05 | 0.004641460594 | False | gate_failed | `capacity-scan-bessel-n12` |
| short | bessel | 16 | 7.56361e-05 | 0.0006853114879 | False | gate_failed | `capacity-scan-bessel-n16` |
| short | bessel | 20 | 7.506455e-05 | 0.0002786400125 | False | gate_failed | `capacity-scan-bessel-n20` |
| long | gaussian | 96 | 3.10478e-05 | 0.0002327675691 | True | dominated | `capacity-scan-gaussian-n96-long` |
| long | gaussian | 128 | 3.157368e-05 | 0.0003939372942 | True | dominated | `retrain-20261002-basis-gaussian-default128-long` |
| long | gaussian | 160 | 3.038679e-05 | 0.0003176335808 | True | dominated | `capacity-scan-gaussian-n160-long` |
| long | bessel | 12 | 3.214449e-05 | 0.0004190707443 | True | dominated | `capacity-scan-bessel-n12-long` |
| long | bessel | 16 | 3.028999e-05 | 0.000562791332 | True | dominated | `capacity-scan-bessel-n16-long` |
| long | bessel | 20 | 2.96759e-05 | 0.0002196547216 | True | pareto | `capacity-scan-bessel-n20-long` |

## Gate And Pareto

| Stage | Budget | Best MAE | Threshold | Pareto |
|---|---:|---:|---:|---|
| short | 44000 | 5.94206e-05 | 7.130472e-05 | G96, G128 |
| long | 202000 | 2.96759e-05 | 3.561108e-05 | B20 |

## Within-Family Trends

| Stage | Family | Basis sequence | MAE trend | DTR trend | Best MAE basis | Best DTR basis |
|---|---|---|---|---|---:|---:|
| short | gaussian | 96 -> 128 -> 160 | monotonic increasing | U-shape / reversal | 96 | 128 |
| short | bessel | 12 -> 16 -> 20 | monotonic decreasing | monotonic decreasing | 20 | 20 |
| long | gaussian | 96 -> 128 -> 160 | inverted-U / reversal | inverted-U / reversal | 160 | 96 |
| long | bessel | 12 -> 16 -> 20 | monotonic decreasing | inverted-U / reversal | 20 | 20 |

## Short To Long

Delta = long - short; relative delta = delta / short.

| Family | Basis | Delta MAE | Relative delta MAE | Delta DTR | Relative delta DTR | Outcome |
|---|---:|---:|---:|---:|---:|---|
| gaussian | 96 | -2.83728e-05 | -47.749% | -0.0006068610486 | -72.277% | both improve |
| gaussian | 128 | -3.212659e-05 | -50.434% | 0.0001524029692 | +63.098% | MAE improves, DTR worsens |
| gaussian | 160 | -3.643014e-05 | -54.522% | 2.06526584e-05 | +6.954% | MAE improves, DTR worsens |
| bessel | 12 | -4.43761e-05 | -57.992% | -0.00422238985 | -90.971% | both improve |
| bessel | 16 | -4.534611e-05 | -59.953% | -0.0001225201559 | -17.878% | both improve |
| bessel | 20 | -4.538865e-05 | -60.466% | -5.89852909e-05 | -21.169% | both improve |

## Completeness

All 12 positions complete.

Figures: ../basis-size-comparison/{mae_vs_basis,dtr_vs_basis,mae_vs_dtr_pareto,short_to_long_arrows}.{png,svg,pdf}.
Historical figure directories are retained and excluded from this current matrix.
