# v3 gated checkpoint evaluation

Updated: 2026-10-02T10:40:21.956558+00:00

MAE is reused from original best-checkpoint logs. Perturbed states have no reference MAE.
Gate: validation MAE <= 1.20 * best available completed v3 MAE within material, stage and budget.
Short basis reruns are v3. Formal and auxiliary protocols are reported separately.
Historical basis models do not enter current capacity ranking.

Selected: 42. Status: {"unavailable": 7, "completed": 32, "failed": 1, "running": 2}

Remaining array concurrency limit: 8; one GPU per model.

| Material | Stage | Available | Selected | Best MAE | Gate |
|---|---|---:|---:|---:|---:|
| CrI3 | long | 6 | 6 | 4.616810000e-05 | 5.540172000e-05 |
| CrI3 | short | 25 | 24 | 8.012742000e-05 | 9.615290400e-05 |
| NiBr2 | long | 6 | 5 | 2.993916000e-05 | 3.592699200e-05 |
| NiBr2 | short | 13 | 7 | 5.724288000e-05 | 6.869145600e-05 |

| Material | Model | Validation MAE | Test MAE | Formal mean | Status |
|---|---|---:|---:|---:|---|
| CrI3 | basis-short-rerun-20260927-basis-bessel-n12-2026-09-28_04-00-12 | 8.316525000e-05 | 7.914522000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n16-2026-09-28_04-03-50 | 8.178485000e-05 | 7.801916000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n32-2026-09-28_07-31-48 | 8.293894000e-05 | 7.910010000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n64-2026-09-28_08-04-51 | 8.427010000e-05 | 8.057528000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n32-2026-09-27_23-25-10 | 8.012742000e-05 | 7.615347000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n64-2026-09-28_00-04-13 | 8.243198000e-05 | 7.862957000e-05 | unavailable | unavailable |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n96-2026-09-28_03-32-25 | 8.044564000e-05 | 7.669433000e-05 | unavailable | unavailable |
| CrI3 | v3-basis-bessel-n192-2026-09-26_14-12-23 | 8.512860000e-05 | 8.080260000e-05 | 3.136261467e-03 | completed |
| CrI3 | v3-basis-bessel-n288-2026-09-26_22-06-35 | 8.483982000e-05 | 8.021678000e-05 | 3.098005186e-03 | completed |
| CrI3 | v3-basis-bessel-n384-2026-09-26_22-08-58 | 8.321677000e-05 | 7.879823000e-05 | 2.088539924e-03 | completed |
| CrI3 | v3-basis-gaussian-n192-2026-09-26_13-59-16 | 8.234003000e-05 | 7.846717000e-05 | 4.108382158e-03 | completed |
| CrI3 | v3-basis-gaussian-n288-2026-09-26_13-59-40 | 8.213123000e-05 | 7.811136000e-05 | 2.667828543e-03 | completed |
| CrI3 | v3-basis-gaussian-n32-long-2026-09-28_16-32-23 | 4.839847000e-05 | 4.592646000e-05 | 2.540105174e-03 | completed |
| CrI3 | v3-basis-gaussian-n576-2026-09-26_14-10-56 | 8.205951000e-05 | 7.785483000e-05 | 3.439359976e-03 | completed |
| CrI3 | v3-basis-gaussian-n96-long-2026-09-28_16-47-54 | 4.718937000e-05 | 4.474178000e-05 | 2.800736213e-03 | completed |
| CrI3 | v3-batch-4-2026-09-24_15-24-36 | 9.390906000e-05 | 8.921753000e-05 | 2.031757554e-03 | completed |
| CrI3 | v3-blocks-5-2026-09-24_14-13-21 | 9.289257000e-05 | 8.812373000e-05 | 2.394458767e-03 | completed |
| CrI3 | v3-capacity-scan-bessel-n12-2026-09-30_00-18-10 | 8.304154000e-05 | 7.905840000e-05 | 3.069384329e-03 | completed |
| CrI3 | v3-capacity-scan-bessel-n16-2026-09-30_02-07-09 | 8.131116000e-05 | 7.750273000e-05 | 3.778023669e-03 | completed |
| CrI3 | v3-capacity-scan-bessel-n16-long-2026-09-30_11-36-06 | 4.752744000e-05 | 4.517771000e-05 | 3.289908194e-03 | completed |
| CrI3 | v3-capacity-scan-bessel-n20-2026-09-30_02-07-29 | 8.335813000e-05 | 7.957004000e-05 | 3.494016336e-03 | completed |
| CrI3 | v3-capacity-scan-gaussian-n160-2026-09-29_23-17-24 | 8.181373000e-05 | 7.788860000e-05 | 2.297870426e-03 | completed |
| CrI3 | v3-capacity-scan-gaussian-n160-long-2026-09-30_11-54-00 | 4.743669000e-05 | 4.494177000e-05 | 2.488583594e-03 | completed |
| CrI3 | v3-capacity-scan-gaussian-n96-2026-09-29_19-50-50 | 8.049959000e-05 | 7.665077000e-05 | 3.712521111e-03 | completed |
| CrI3 | v3-irreps-medium-wide-2026-09-24_14-13-21 | 9.225369000e-05 | 8.856289000e-05 | 3.628292390e-03 | completed |
| CrI3 | v3-irreps-wide-2026-09-24_14-13-21 | 8.686546000e-05 | 8.272998000e-05 | 2.797515647e-03 | completed |
| CrI3 | v3-wide-batch-4-2026-09-24_20-35-04 | 8.375276000e-05 | 7.982262000e-05 | 2.045090483e-03 | completed |
| CrI3 | v3-wide-batch-4-long-2026-09-27_23-16-05 | 4.616810000e-05 | 4.371546000e-05 | 2.306510192e-03 | completed |
| CrI3 | v3-wide-blocks-5-2026-09-24_20-31-56 | 8.267267000e-05 | 7.858204000e-05 | 3.551479309e-03 | completed |
| CrI3 | v3-wide-blocks-5-long-2026-09-28_15-10-49 | 4.884883000e-05 | 4.631770000e-05 | 3.551799983e-03 | completed |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n32-2026-09-28_12-37-35 | 5.965501000e-05 | 5.809415000e-05 | 1.393908350e-03 | completed |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n64-2026-09-28_13-43-42 | 6.287185000e-05 | 6.147487000e-05 | 6.308807641e-04 | completed |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n192-2026-09-28_11-28-05 | 5.724288000e-05 | 5.568716000e-05 | 2.311655654e-04 | completed |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n64-2026-09-28_10-53-23 | 5.927523000e-05 | 5.773231000e-05 | 2.134387617e-04 | completed |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n96-2026-09-28_11-03-16 | 5.927618000e-05 | 5.761421000e-05 | 1.722651161e-03 | completed |
| NiBr2 | v3-basis-gaussian-n192-long-2026-09-29_05-17-29 | 2.993916000e-05 | 2.926815000e-05 | 2.250755229e-04 | completed |
| NiBr2 | v3-basis-gaussian-n96-long-2026-09-29_06-48-54 | 3.123833000e-05 | 3.084015000e-05 | 1.936687026e-04 | completed |
| NiBr2 | v3-capacity-scan-gaussian-n160-2026-09-30_02-55-42 | 6.681693000e-05 | 6.548080000e-05 | 3.134494154e-04 | completed |
| NiBr2 | v3-capacity-scan-gaussian-n160-long-2026-09-30_11-54-02 | 3.038679000e-05 | 3.000470000e-05 | 3.175634742e-04 | completed |
| NiBr2 | v3-capacity-scan-gaussian-n96-2026-09-30_02-55-42 | 5.942060000e-05 | 5.771932000e-05 | 1.102712599e-03 | failed |
| NiBr2 | v3-capacity-scan-gaussian-n96-long-2026-09-30_11-54-00 | 3.104780000e-05 | 3.053516000e-05 | unavailable | running |
| NiBr2 | v3-wide-lr-2p5e-4-long-2026-09-27_23-16-20 | 3.263041000e-05 | 3.217437000e-05 | unavailable | running |

Indexed completed models missing checkpoints: 13.
See excluded.csv for unavailable checkpoints, incomplete training and gate exclusions.
Low SNR is a reliability flag; it does not change the formal residual. Response strength is descriptive.
