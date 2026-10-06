# NiBr2 Basis Size Comparison

Formal current matrix from per-run `results.csv` files; only `status=done` and `metric_version=se-taylor-v1` are accepted.
Gaussian 128 is reported as `absolute_basis_num=128` although DeepH stores `basis_num=0`.

| Stage | Family | Absolute basis | Validation MAE | DTR mean | Gate | Pareto | Run |
|---|---|---:|---:|---:|---|---|---|
| short | gaussian | 96 | 5.94206e-05 | 0.00083962862 | True | pareto | `capacity-scan-gaussian-n96` |
| short | gaussian | 128 | 6.370027e-05 | 0.00024153433 | True | pareto | `retrain-20261002-basis-gaussian-default128` |
| short | gaussian | 160 | 6.681693e-05 | 0.00029698092 | True | dominated | `capacity-scan-gaussian-n160` |
| short | bessel | 12 | 7.652059e-05 | 0.0046414606 | False | gate_failed | `capacity-scan-bessel-n12` |
| short | bessel | 16 | 7.56361e-05 | 0.00068531149 | False | gate_failed | `capacity-scan-bessel-n16` |
| short | bessel | 20 | 7.506455e-05 | 0.00027864001 | False | gate_failed | `capacity-scan-bessel-n20` |
| long | gaussian | 96 | 3.10478e-05 | 0.00023276757 | True | dominated | `capacity-scan-gaussian-n96-long` |
| long | gaussian | 128 | 3.157368e-05 | 0.00039393729 | True | dominated | `retrain-20261002-basis-gaussian-default128-long` |
| long | gaussian | 160 | 3.038679e-05 | 0.00031763358 | True | dominated | `capacity-scan-gaussian-n160-long` |
| long | bessel | 12 | 3.214449e-05 | 0.00041907074 | True | dominated | `capacity-scan-bessel-n12-long` |
| long | bessel | 16 | 3.028999e-05 | 0.00056279133 | True | dominated | `capacity-scan-bessel-n16-long` |
| long | bessel | 20 | 2.96759e-05 | 0.00021965472 | True | pareto | `capacity-scan-bessel-n20-long` |

## Gate thresholds
- short (44,000 steps): best MAE `5.94206e-05`, threshold `7.130472e-05`.
- long (202,000 steps): best MAE `2.96759e-05`, threshold `3.561108e-05`.

## Within-family trends
- short gaussian (96 -> 128 -> 160): MAE non-decreasing (best 96); DTR non-monotonic (best 128).
- short bessel (12 -> 16 -> 20): MAE non-increasing (best 20); DTR non-increasing (best 20).
- long gaussian (96 -> 128 -> 160): MAE non-monotonic (best 160); DTR non-monotonic (best 96).
- long bessel (12 -> 16 -> 20): MAE non-increasing (best 20); DTR non-monotonic (best 20).

## Short to long paired changes

| Family | Basis | ΔMAE | Relative ΔMAE | ΔDTR | Relative ΔDTR |
|---|---:|---:|---:|---:|---:|
| gaussian | 96 | -2.83728e-05 | -47.749% | -0.00060686105 | -72.277% |
| gaussian | 128 | -3.212659e-05 | -50.434% | 0.00015240297 | 63.098% |
| gaussian | 160 | -3.643014e-05 | -54.522% | 2.0652658e-05 | 6.954% |
| bessel | 12 | -4.43761e-05 | -57.992% | -0.0042223898 | -90.971% |
| bessel | 16 | -4.534611e-05 | -59.953% | -0.00012252016 | -17.878% |
| bessel | 20 | -4.538865e-05 | -60.466% | -5.8985291e-05 | -21.169% |
