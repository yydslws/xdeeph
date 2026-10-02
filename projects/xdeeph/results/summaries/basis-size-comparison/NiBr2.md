# NiBr2 Basis Size Comparison

Formal metric: `se-taylor-v1`, arithmetic mean; missing data remains unavailable.
MAE filter: MAE <= 1.20 * best completed MAE within material, stage and budget.
Accuracy-smoothness trade-off (Pareto front) uses MAE and the formal mean residual.
Response amplitude is diagnostic. Historical rows remain visible outside current ranking.
The default configuration is Gaussian 128 (`basis_num = 0`) for both materials.
NiBr2's historical `baseline` (Job 13234) completed with validation MAE
`8.216071e-5`; its run record is retained, but the current checkpoint is missing.
Its backbone also differs from the fixed-backbone capacity scan. The separate
capacity-scan Gaussian 128 candidate has no confirmed output.

| stage | budget | basis_type | basis_num | absolute_basis_num | validation_mae | test_mae | accuracy_gate_pass | directional_taylor_residual_mean | directional_taylor_residual_median | directional_taylor_residual_p90 | directional_taylor_residual_worst | directional_taylor_residual_worst_structure | pareto_status | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long | 202000.0 | gaussian | 160 | 160 | 3.038679e-05 | 3.00047e-05 | True | 0.0003176335808 | 0.00031972965155 | 0.00034756969005 | 0.0003530614151 | 294 | pareto | capacity-scan-gaussian-n160-long |
| long | 202000.0 | gaussian | 96 | 96 | 3.10478e-05 | 3.053516e-05 | True | 0.0002327675691 | 0.00023824596275 | 0.00025347934423 | 0.0002660582526 | 294 | pareto | capacity-scan-gaussian-n96-long |
| short | 44000.0 | bessel | 48 | 48 |  |  |  |  |  |  |  |  | metric_unavailable | basis-bessel-c0p5 |
| short | 44000.0 | bessel | 96 | 96 |  |  |  |  |  |  |  |  | metric_unavailable | basis-bessel-c1 |
| short | 44000.0 | bessel | 192 | 192 | 5.675083e-05 |  | True |  |  |  |  |  | metric_unavailable | basis-bessel-c2 |
| short | 44000.0 | bessel | 288 | 288 | 5.373449e-05 |  | True |  |  |  |  |  | metric_unavailable | basis-bessel-c3 |
| short | 44000.0 | bessel | 384 | 384 | 5.539935e-05 |  | True |  |  |  |  |  | metric_unavailable | basis-bessel-c4 |
| short | 44000.0 | gaussian | 96 | 96 |  |  |  |  |  |  |  |  | metric_unavailable | basis-gaussian-c1 |
| short | 44000.0 | gaussian | 192 | 192 | 5.613246e-05 |  | True |  |  |  |  |  | metric_unavailable | basis-gaussian-c2 |
| short | 44000.0 | gaussian | 288 | 288 | 5.819885e-05 |  | True |  |  |  |  |  | metric_unavailable | basis-gaussian-c3 |
| short | 44000.0 | gaussian | 576 | 576 | 7.468308e-05 |  | False |  |  |  |  |  | metric_unavailable | basis-gaussian-c6 |
| short | 44000.0 | bessel | 12 | 12 | 7.652059e-05 | 7.514619e-05 | False |  |  |  |  |  | gate_failed | capacity-scan-bessel-n12 |
| short | 44000.0 | bessel | 16 | 16 | 7.56361e-05 | 7.448809e-05 | False |  |  |  |  |  | gate_failed | capacity-scan-bessel-n16 |
| short | 44000.0 | bessel | 20 | 20 | 7.506455e-05 | 7.396426e-05 | False |  |  |  |  |  | gate_failed | capacity-scan-bessel-n20 |
| short | 44000.0 | gaussian | 0 | 128 |  |  |  |  |  |  |  |  | metric_unavailable | capacity-scan-gaussian-default128 |
| short | 44000.0 | gaussian | 160 | 160 | 6.681693e-05 | 6.54808e-05 | True | 0.0002969809224 | 0.00029686513605000004 | 0.00033695082381 | 0.0003497460158 | 181 | pareto | capacity-scan-gaussian-n160 |
| short | 44000.0 | gaussian | 96 | 96 | 5.94206e-05 | 5.771932e-05 | True | 0.0008396286177 | 0.000797425095 | 0.00099824208506 | 0.00106047381 | 294 | pareto | capacity-scan-gaussian-n96 |
