# CrI3 Basis Size Comparison

Snapshot: 2026-10-06T19:41:10+08:00. 12/12 complete.
Source: formal per-run results only; status=done, metric=se-taylor-v1.
Training config/log and 8 directional residuals verified. Gaussian 128 is encoded as basis_num=0.
Gate is MAE <= 1.20 * group best; groups are material x stage x budget.
Lower validation MAE and lower fixed-|m| DTR mean are preferred.

| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate pass | Pareto status | Run |
|---|---|---:|---:|---:|---|---|---|
| short | gaussian | 96 | 8.049959e-05 | 0.003236199225 | True | pareto | `capacity-scan-gaussian-n96` |
| short | gaussian | 128 | 8.222148e-05 | 0.003286584146 | True | dominated | `retrain-20261002-basis-gaussian-default128` |
| short | gaussian | 160 | 8.181373e-05 | 0.002276213759 | True | pareto | `capacity-scan-gaussian-n160` |
| short | bessel | 12 | 8.304154e-05 | 0.002769014495 | True | dominated | `capacity-scan-bessel-n12` |
| short | bessel | 16 | 8.131116e-05 | 0.003543663208 | True | dominated | `capacity-scan-bessel-n16` |
| short | bessel | 20 | 8.335813e-05 | 0.003344574593 | True | dominated | `capacity-scan-bessel-n20` |
| long | gaussian | 96 | 4.848046e-05 | 0.002867717716 | True | dominated | `capacity-scan-gaussian-n96-long` |
| long | gaussian | 128 | 4.936064e-05 | 0.00332746466 | True | dominated | `retrain-20261002-basis-gaussian-default128-long` |
| long | gaussian | 160 | 4.743669e-05 | 0.002557155438 | True | pareto | `capacity-scan-gaussian-n160-long` |
| long | bessel | 12 | 4.807457e-05 | 0.002292686619 | True | pareto | `capacity-scan-bessel-n12-long` |
| long | bessel | 16 | 4.752744e-05 | 0.003161613231 | True | dominated | `capacity-scan-bessel-n16-long` |
| long | bessel | 20 | 4.786239e-05 | 0.00354662415 | True | dominated | `capacity-scan-bessel-n20-long` |

## Gate And Pareto

| Stage | Budget | Best MAE | Threshold | Pareto |
|---|---:|---:|---:|---|
| short | 44000 | 8.049959e-05 | 9.6599508e-05 | G96, G160 |
| long | 202000 | 4.743669e-05 | 5.6924028e-05 | G160, B12 |

## Within-Family Trends

| Stage | Family | Basis sequence | MAE trend | DTR trend | Best MAE basis | Best DTR basis |
|---|---|---|---|---|---:|---:|
| short | gaussian | 96 -> 128 -> 160 | inverted-U / reversal | inverted-U / reversal | 96 | 160 |
| short | bessel | 12 -> 16 -> 20 | U-shape / reversal | inverted-U / reversal | 16 | 12 |
| long | gaussian | 96 -> 128 -> 160 | inverted-U / reversal | inverted-U / reversal | 160 | 160 |
| long | bessel | 12 -> 16 -> 20 | U-shape / reversal | monotonic increasing | 16 | 12 |

## Short To Long

Delta = long - short; relative delta = delta / short.

| Family | Basis | Delta MAE | Relative delta MAE | Delta DTR | Relative delta DTR | Outcome |
|---|---:|---:|---:|---:|---:|---|
| gaussian | 96 | -3.201913e-05 | -39.776% | -0.000368481509 | -11.386% | both improve |
| gaussian | 128 | -3.286084e-05 | -39.966% | 4.0880514e-05 | +1.244% | MAE improves, DTR worsens |
| gaussian | 160 | -3.437704e-05 | -42.019% | 0.000280941679 | +12.342% | MAE improves, DTR worsens |
| bessel | 12 | -3.496697e-05 | -42.108% | -0.000476327876 | -17.202% | both improve |
| bessel | 16 | -3.378372e-05 | -41.549% | -0.000382049977 | -10.781% | both improve |
| bessel | 20 | -3.549574e-05 | -42.582% | 0.000202049557 | +6.041% | MAE improves, DTR worsens |

## Completeness

All 12 positions complete.

Figures: ../basis-size-comparison/{mae_vs_basis,dtr_vs_basis,mae_vs_dtr_pareto,short_to_long_arrows}.{png,svg,pdf}.
Historical figure directories are retained and excluded from this current matrix.
