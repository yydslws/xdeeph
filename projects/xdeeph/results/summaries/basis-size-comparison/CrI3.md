# CrI3 Basis Size Comparison

Formal current matrix from per-run `results.csv` files; only `status=done` and `metric_version=se-taylor-v1` are accepted.
Gaussian 128 is reported as `absolute_basis_num=128` although DeepH stores `basis_num=0`.

| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate | Pareto | Run |
|---|---|---:|---:|---:|---|---|---|
| short | gaussian | 96 | 8.049959e-05 | 0.0032361992 | True | pareto | `capacity-scan-gaussian-n96` |
| short | gaussian | 128 | 8.222148e-05 | 0.0032865841 | True | dominated | `retrain-20261002-basis-gaussian-default128` |
| short | gaussian | 160 | 8.181373e-05 | 0.0022762138 | True | pareto | `capacity-scan-gaussian-n160` |
| short | bessel | 12 | 8.304154e-05 | 0.0027690145 | True | dominated | `capacity-scan-bessel-n12` |
| short | bessel | 16 | 8.131116e-05 | 0.0035436632 | True | dominated | `capacity-scan-bessel-n16` |
| short | bessel | 20 | 8.335813e-05 | 0.0033445746 | True | dominated | `capacity-scan-bessel-n20` |
| long | gaussian | 96 | 4.848046e-05 | 0.0028677177 | True | dominated | `capacity-scan-gaussian-n96-long` |
| long | gaussian | 128 | 4.936064e-05 | 0.0033274647 | True | dominated | `retrain-20261002-basis-gaussian-default128-long` |
| long | gaussian | 160 | 4.743669e-05 | 0.0025571554 | True | pareto | `capacity-scan-gaussian-n160-long` |
| long | bessel | 12 | 4.807457e-05 | 0.0022926866 | True | pareto | `capacity-scan-bessel-n12-long` |
| long | bessel | 16 | 4.752744e-05 | 0.0031616132 | True | dominated | `capacity-scan-bessel-n16-long` |
| long | bessel | 20 | 4.786239e-05 | 0.0035466241 | True | dominated | `capacity-scan-bessel-n20-long` |

## Gate thresholds
- short (44,000 steps): best MAE `8.049959e-05`, threshold `9.6599508e-05`.
- long (202,000 steps): best MAE `4.743669e-05`, threshold `5.6924028e-05`.

## Within-family trends
- short gaussian (96 -> 128 -> 160): MAE non-monotonic (best 96); DTR non-monotonic (best 160).
- short bessel (12 -> 16 -> 20): MAE non-monotonic (best 16); DTR non-monotonic (best 12).
- long gaussian (96 -> 128 -> 160): MAE non-monotonic (best 160); DTR non-monotonic (best 160).
- long bessel (12 -> 16 -> 20): MAE non-monotonic (best 16); DTR non-decreasing (best 12).

## Short to long paired changes

| Family | Basis | ΔMAE | Relative ΔMAE | ΔDTR | Relative ΔDTR |
|---|---:|---:|---:|---:|---:|
| gaussian | 96 | -3.201913e-05 | -39.776% | -0.00036848151 | -11.386% |
| gaussian | 128 | -3.286084e-05 | -39.966% | 4.0880514e-05 | 1.244% |
| gaussian | 160 | -3.437704e-05 | -42.019% | 0.00028094168 | 12.342% |
| bessel | 12 | -3.496697e-05 | -42.108% | -0.00047632788 | -17.202% |
| bessel | 16 | -3.378372e-05 | -41.549% | -0.00038204998 | -10.781% |
| bessel | 20 | -3.549574e-05 | -42.582% | 0.00020204956 | 6.041% |
