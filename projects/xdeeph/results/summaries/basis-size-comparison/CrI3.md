# CrI3 Basis Size Comparison

Formal metric: `se-taylor-v1`, arithmetic mean; missing data remains unavailable.
MAE filter: MAE <= 1.20 * best completed MAE within material, stage and budget.
Accuracy-smoothness trade-off (Pareto front) uses MAE and the formal mean residual.
Response amplitude is diagnostic. Historical rows remain visible outside current ranking.
The default configuration is Gaussian 128 (`basis_num = 0`) for both materials.
CrI3 Gaussian 128 has validation evidence but no completed formal residual.

| stage | budget | basis_type | basis_num | absolute_basis_num | validation_mae | test_mae | accuracy_gate_pass | directional_taylor_residual_mean | directional_taylor_residual_median | directional_taylor_residual_p90 | directional_taylor_residual_worst | directional_taylor_residual_worst_structure | pareto_status | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long | 202000.0 | bessel | 192 | 192 |  |  |  |  |  |  |  |  | metric_unavailable | basis-bessel-c2-long |
| long | 202000.0 | gaussian | 288 | 288 |  |  |  |  |  |  |  |  | metric_unavailable | basis-gaussian-c3-long |
| long | 202000.0 | bessel | 16 | 16 | 4.752744e-05 | 4.517771e-05 | True | 0.003161613231 | 0.0031462686425 | 0.0032722100126999997 | 0.003307086413 | 84_4 | dominated | capacity-scan-bessel-n16-long |
| long | 202000.0 | gaussian | 160 | 160 | 4.743669e-05 | 4.494177e-05 | True | 0.002557155438 | 0.002557999975 | 0.0026405584031 | 0.002645054081 | 84_4 | pareto | capacity-scan-gaussian-n160-long |
| short | 44000.0 | bessel | 48 | 48 |  |  |  |  |  |  |  |  | metric_unavailable | basis-bessel-c0p5 |
| short | 44000.0 | bessel | 96 | 96 |  |  |  |  |  |  |  |  | metric_unavailable | basis-bessel-c1 |
| short | 44000.0 | bessel | 192 | 192 | 8.51286e-05 | 8.08026e-05 | True |  |  |  |  |  | metric_unavailable | basis-bessel-c2 |
| short | 44000.0 | bessel | 288 | 288 | 8.483982e-05 | 8.021678e-05 | True |  |  |  |  |  | metric_unavailable | basis-bessel-c3 |
| short | 44000.0 | bessel | 384 | 384 | 8.321677e-05 | 7.879823e-05 | True |  |  |  |  |  | metric_unavailable | basis-bessel-c4 |
| short | 44000.0 | gaussian | 96 | 96 |  |  |  |  |  |  |  |  | metric_unavailable | basis-gaussian-c1 |
| short | 44000.0 | gaussian | 192 | 192 | 8.234003e-05 | 7.846717e-05 | True |  |  |  |  |  | metric_unavailable | basis-gaussian-c2 |
| short | 44000.0 | gaussian | 288 | 288 | 8.213123e-05 | 7.811136e-05 | True |  |  |  |  |  | metric_unavailable | basis-gaussian-c3 |
| short | 44000.0 | gaussian | 576 | 576 | 8.205951e-05 | 7.785483e-05 | True |  |  |  |  |  | metric_unavailable | basis-gaussian-c6 |
| short | 44000.0 | bessel | 12 | 12 | 8.304154e-05 | 7.90584e-05 | True | 0.002769014495 | 0.0026995450890000003 | 0.003003606548 | 0.003137324146 | 74_9 | dominated | capacity-scan-bessel-n12 |
| short | 44000.0 | bessel | 16 | 16 | 8.131116e-05 | 7.750273e-05 | True | 0.003543663208 | 0.003554848709 | 0.003664352192 | 0.003731110856 | 32_6 | dominated | capacity-scan-bessel-n16 |
| short | 44000.0 | bessel | 20 | 20 | 8.335813e-05 | 7.957004e-05 | True | 0.003344574593 | 0.00334829426 | 0.0035031811889 | 0.003534879606 | 32_6 | dominated | capacity-scan-bessel-n20 |
| short | 44000.0 | gaussian | 0 | 128 | 8.240237e-05 |  |  |  |  |  |  |  | metric_unavailable | capacity-scan-gaussian-default128 |
| short | 44000.0 | gaussian | 160 | 160 | 8.181373e-05 | 7.78886e-05 | True | 0.002276213759 | 0.002275517641 | 0.002432701138 | 0.002493949696 | 84_4 | pareto | capacity-scan-gaussian-n160 |
| short | 44000.0 | gaussian | 96 | 96 | 8.049959e-05 | 7.665077e-05 | True | 0.003236199225 | 0.0032151418715 | 0.0034097590886000002 | 0.003422668238 | 20_7 | pareto | capacity-scan-gaussian-n96 |
