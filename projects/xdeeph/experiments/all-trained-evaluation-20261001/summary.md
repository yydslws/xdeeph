# All trained checkpoint evaluation

Every completed checkpoint is eligible for measurement, regardless of accuracy gate.
Formal metric: unchanged se-taylor-v1. Materials and protocols are analyzed separately.
Response amplitudes use the existing fixed-magnitude tangent samples; they are diagnostic, not an objective.

| Material | Checkpoints | Formal available | Full/onsite/hopping response available | Pending/failed |
|---|---:|---:|---:|---:|
| CrI3 | 60 | 27 | 10 | 50 |
| NiBr2 | 46 | 16 | 0 | 46 |

## Models

| Material | Model | Basis | Budget | Validation MAE | Formal evaluation |
|---|---|---|---:|---:|---|
| CrI3 | historical-baseline-2026-09-19_19-12-21 | None None | 44000 | 0.0001031609 | pending |
| CrI3 | historical-batch-16-2026-09-21_08-09-05 | None None | 44000 | 0.0002824046 | pending |
| CrI3 | historical-batch-2-2026-09-20_12-42-07 | None None | 44000 | 0.0001004817 | pending |
| CrI3 | historical-batch-4-2026-09-20_12-42-07 | None None | 44000 | 9.674679e-05 | pending |
| CrI3 | historical-batch-4-long-2026-09-21_15-11-10 | None None | 202000 | 5.71546e-05 | pending |
| CrI3 | historical-batch-8-2026-09-21_08-08-37 | None None | 44000 | 0.0001296506 | pending |
| CrI3 | historical-blocks-2-2026-09-20_14-31-49 | None None | 44000 | 0.000107114 | pending |
| CrI3 | historical-blocks-4-2026-09-20_16-09-10 | None None | 44000 | 0.0001005227 | pending |
| CrI3 | historical-blocks-5-2026-09-21_08-49-30 | None None | 44000 | 9.667159e-05 | pending |
| CrI3 | historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40 | None None | 202000 | 5.585229e-05 | pending |
| CrI3 | historical-blocks-5-long-2026-09-21_14-41-01 | None None | 202000 | 5.851984e-05 | pending |
| CrI3 | historical-blocks-6-2026-09-21_14-41-01 | None None | 44000 | 9.706799e-05 | pending |
| CrI3 | historical-dropout-0p05-2026-09-22_11-51-53 | None None | 44000 | 0.0001029564 | pending |
| CrI3 | historical-irreps-add-l6-2026-09-23_01-10-34 | None None | 44000 | 0.0001019831 | pending |
| CrI3 | historical-irreps-low-heavy-2026-09-23_01-10-34 | None None | 44000 | 0.0001070929 | pending |
| CrI3 | historical-irreps-medium-wide-2026-09-23_10-19-31 | None None | 44000 | 9.317281e-05 | pending |
| CrI3 | historical-irreps-mid-high-2026-09-23_01-10-34 | None None | 44000 | 0.0001012181 | pending |
| CrI3 | historical-irreps-wide-2026-09-23_01-10-34 | None None | 44000 | 9.031568e-05 | pending |
| CrI3 | historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17 | None None | 202000 | 5.208598e-05 | pending |
| CrI3 | historical-irreps-wide-batch-4-long-2026-09-23_14-12-23 | None None | 202000 | 5.409917e-05 | pending |
| CrI3 | historical-irreps-wide-long-2026-09-23_14-12-23 | None None | 202000 | 5.686841e-05 | pending |
| CrI3 | historical-lr-1e-3-2026-09-20_18-27-06 | None None | 44000 | 0.0001717176 | pending |
| CrI3 | historical-lr-1p25e-4-2026-09-22_15-13-14 | None None | 44000 | 0.0001482837 | pending |
| CrI3 | historical-lr-1p75e-4-2026-09-22_15-25-55 | None None | 44000 | 0.0001237413 | pending |
| CrI3 | historical-lr-2e-3-2026-09-20_18-27-06 | None None | 44000 | 0.0006434586 | pending |
| CrI3 | historical-lr-2p5e-4-2026-09-20_19-47-14 | None None | 44000 | 0.0001106287 | pending |
| CrI3 | historical-lr-3p5e-4-resume-2026-09-22_18-33-02 | None None | 44000 | 0.0001046508 | pending |
| CrI3 | historical-lr-7e-4-resume-2026-09-22_18-33-02 | None None | 44000 | 0.0001043173 | pending |
| CrI3 | historical-muon-beta-2026-09-20_11-27-21 | None None | 44000 | 0.0001023591 | pending |
| CrI3 | v3-baseline-2026-09-24_14-13-21 | gaussian 128 | 44000 | 0.0001001869 | pending |
| CrI3 | v3-basis-bessel-n192-2026-09-26_14-12-23 | bessel 192 | 44000 | 8.51286e-05 | completed |
| CrI3 | v3-basis-bessel-n288-2026-09-26_22-06-35 | bessel 288 | 44000 | 8.483982e-05 | completed |
| CrI3 | v3-basis-bessel-n384-2026-09-26_22-08-58 | bessel 384 | 44000 | 8.321677e-05 | completed |
| CrI3 | v3-basis-gaussian-n192-2026-09-26_13-59-16 | gaussian 192 | 44000 | 8.234003e-05 | completed |
| CrI3 | v3-basis-gaussian-n288-2026-09-26_13-59-40 | gaussian 288 | 44000 | 8.213123e-05 | completed |
| CrI3 | v3-basis-gaussian-n576-2026-09-26_14-10-56 | gaussian 576 | 44000 | 8.205951e-05 | completed |
| CrI3 | v3-basis-gaussian-n32-long-2026-09-28_16-32-23 | gaussian 32 | 202000 | 4.839847e-05 | completed |
| CrI3 | v3-basis-gaussian-n96-long-2026-09-28_16-47-54 | gaussian 96 | 202000 | 4.718937e-05 | completed |
| CrI3 | v3-batch-4-2026-09-24_15-24-36 | gaussian 128 | 44000 | 9.390906e-05 | pending |
| CrI3 | v3-blocks-5-2026-09-24_14-13-21 | gaussian 128 | 44000 | 9.289257e-05 | pending |
| CrI3 | v3-capacity-scan-bessel-n12-2026-09-30_00-18-10 | bessel 12 | 44000 | 8.304154e-05 | completed |
| CrI3 | v3-capacity-scan-bessel-n16-2026-09-30_02-07-09 | bessel 16 | 44000 | 8.131116e-05 | completed |
| CrI3 | v3-capacity-scan-bessel-n16-long-2026-09-30_11-36-06 | bessel 16 | 202000 | 4.752744e-05 | reused |
| CrI3 | v3-capacity-scan-bessel-n20-2026-09-30_02-07-29 | bessel 20 | 44000 | 8.335813e-05 | reused |
| CrI3 | v3-capacity-scan-gaussian-n160-2026-09-29_23-17-24 | gaussian 160 | 44000 | 8.181373e-05 | reused |
| CrI3 | v3-capacity-scan-gaussian-n160-long-2026-09-30_11-54-00 | gaussian 160 | 202000 | 4.743669e-05 | reused |
| CrI3 | v3-capacity-scan-gaussian-n96-2026-09-29_19-50-50 | gaussian 96 | 44000 | 8.049959e-05 | reused |
| CrI3 | v3-irreps-medium-wide-2026-09-24_14-13-21 | gaussian 128 | 44000 | 9.225369e-05 | pending |
| CrI3 | v3-irreps-wide-2026-09-24_14-13-21 | gaussian 128 | 44000 | 8.686546e-05 | reused |
| CrI3 | v3-wide-batch-4-2026-09-24_20-35-04 | gaussian 128 | 44000 | 8.375276e-05 | reused |
| CrI3 | v3-wide-batch-4-long-2026-09-27_23-16-05 | gaussian 128 | 202000 | 4.61681e-05 | reused |
| CrI3 | v3-wide-blocks-5-2026-09-24_20-31-56 | gaussian 128 | 44000 | 8.267267e-05 | reused |
| CrI3 | v3-wide-blocks-5-long-2026-09-28_15-10-49 | gaussian 128 | 202000 | 4.884883e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n12-2026-09-28_04-00-12 | bessel 12 | 44000 | 8.316525e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n16-2026-09-28_04-03-50 | bessel 16 | 44000 | 8.178485e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n32-2026-09-28_07-31-48 | bessel 32 | 44000 | 8.293894e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-bessel-n64-2026-09-28_08-04-51 | bessel 64 | 44000 | 8.42701e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n32-2026-09-27_23-25-10 | gaussian 32 | 44000 | 8.012742e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n64-2026-09-28_00-04-13 | gaussian 64 | 44000 | 8.243198e-05 | reused |
| CrI3 | basis-short-rerun-20260927-basis-gaussian-n96-2026-09-28_03-32-25 | gaussian 96 | 44000 | 8.044564e-05 | reused |
| NiBr2 | historical-baseline-2026-09-19_22-41-02 | None None | 44000 | 8.636779e-05 | pending |
| NiBr2 | historical-batch-2-2026-09-20_20-55-25 | None None | 44000 | 8.427561e-05 | pending |
| NiBr2 | historical-batch-2-long-2026-09-21_19-23-33 | None None | 202000 | 6.077451e-05 | pending |
| NiBr2 | historical-batch-4-2026-09-20_22-16-06 | None None | 44000 | 8.570817e-05 | pending |
| NiBr2 | historical-best-2026-09-20_20-53-09 | None None | 202000 | 5.405681e-05 | pending |
| NiBr2 | historical-blocks-1-2026-09-21_13-08-17 | None None | 44000 | 8.755551e-05 | pending |
| NiBr2 | historical-blocks-2-2026-09-21_00-33-05 | None None | 44000 | 7.004775e-05 | pending |
| NiBr2 | historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17 | None None | 202000 | 3.341112e-05 | pending |
| NiBr2 | historical-blocks-2-long-2026-09-21_18-07-52 | None None | 202000 | 5.770263e-05 | pending |
| NiBr2 | historical-blocks-4-2026-09-21_02-35-27 | None None | 44000 | 8.305359e-05 | pending |
| NiBr2 | historical-dropout-0p05-2026-09-22_12-12-22 | None None | 44000 | 8.034491e-05 | pending |
| NiBr2 | historical-irreps-add-l6-2026-09-23_03-31-51 | None None | 44000 | 7.379195e-05 | pending |
| NiBr2 | historical-irreps-add-l6-4-2026-09-23_10-19-31 | None None | 44000 | 7.840093e-05 | pending |
| NiBr2 | historical-irreps-add-l6-long-2026-09-23_14-12-23 | None None | 202000 | 5.386446e-05 | pending |
| NiBr2 | historical-irreps-low-heavy-2026-09-23_02-26-41 | None None | 44000 | 7.955607e-05 | pending |
| NiBr2 | historical-irreps-mid-high-2026-09-23_01-11-28 | None None | 44000 | 8.361605e-05 | pending |
| NiBr2 | historical-irreps-wide-2026-09-23_02-26-41 | None None | 44000 | 6.918677e-05 | pending |
| NiBr2 | historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17 | None None | 202000 | 3.318229e-05 | pending |
| NiBr2 | historical-irreps-wide-long-2026-09-23_14-12-23 | None None | 202000 | 5.092539e-05 | pending |
| NiBr2 | historical-irreps-wide-lr-2p5e-4-long-2026-09-23_14-12-23 | None None | 202000 | 3.285246e-05 | pending |
| NiBr2 | historical-lr-1e-3-2026-09-21_03-03-43 | None None | 44000 | 0.0001409687 | pending |
| NiBr2 | historical-lr-1p25e-4-2026-09-21_13-22-42 | None None | 44000 | 0.0001051473 | pending |
| NiBr2 | historical-lr-1p75e-4-2026-09-22_20-16-27 | None None | 44000 | 8.473206e-05 | pending |
| NiBr2 | historical-lr-2e-3-2026-09-21_05-34-10 | None None | 44000 | 0.0003293748 | pending |
| NiBr2 | historical-lr-2p5e-4-2026-09-21_06-14-59 | None None | 44000 | 8.083994e-05 | pending |
| NiBr2 | historical-lr-2p5e-4-long-2026-09-22_03-04-47 | None None | 202000 | 3.403619e-05 | pending |
| NiBr2 | historical-lr-3p5e-4-resume-2026-09-22_21-09-42 | None None | 44000 | 8.342542e-05 | pending |
| NiBr2 | v3-basis-gaussian-n192-long-2026-09-29_05-17-29 | gaussian 192 | 202000 | 2.993916e-05 | reused |
| NiBr2 | v3-basis-gaussian-n96-long-2026-09-29_06-48-54 | gaussian 96 | 202000 | 3.123833e-05 | reused |
| NiBr2 | v3-capacity-scan-bessel-n12-2026-09-30_03-45-35 | bessel 12 | 44000 | 7.652059e-05 | pending |
| NiBr2 | v3-capacity-scan-bessel-n16-2026-09-30_03-48-25 | bessel 16 | 44000 | 7.56361e-05 | pending |
| NiBr2 | v3-capacity-scan-bessel-n20-2026-09-30_05-32-06 | bessel 20 | 44000 | 7.506455e-05 | pending |
| NiBr2 | v3-capacity-scan-gaussian-n160-2026-09-30_02-55-42 | gaussian 160 | 44000 | 6.681693e-05 | reused |
| NiBr2 | v3-capacity-scan-gaussian-n160-long-2026-09-30_11-54-02 | gaussian 160 | 202000 | 3.038679e-05 | reused |
| NiBr2 | v3-capacity-scan-gaussian-n96-2026-09-30_02-55-42 | gaussian 96 | 44000 | 5.94206e-05 | reused |
| NiBr2 | v3-capacity-scan-gaussian-n96-long-2026-09-30_11-54-00 | gaussian 96 | 202000 | 3.10478e-05 | reused |
| NiBr2 | v3-wide-irreps-long-2026-09-27_23-18-20 | gaussian 128 | 202000 | 4.406413e-05 | reused |
| NiBr2 | v3-wide-lr-2p5e-4-long-2026-09-27_23-16-20 | gaussian 128 | 202000 | 3.263041e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n12-2026-09-28_11-46-36 | bessel 12 | 44000 | 7.32575e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n16-2026-09-28_11-57-34 | bessel 16 | 44000 | 7.786341e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n32-2026-09-28_12-37-35 | bessel 32 | 44000 | 5.965501e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-bessel-n64-2026-09-28_13-43-42 | bessel 64 | 44000 | 6.287185e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n192-2026-09-28_11-28-05 | gaussian 192 | 44000 | 5.724288e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n32-2026-09-28_08-08-37 | gaussian 32 | 44000 | 7.758033e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n64-2026-09-28_10-53-23 | gaussian 64 | 44000 | 5.927523e-05 | reused |
| NiBr2 | basis-short-rerun-20260927-basis-gaussian-n96-2026-09-28_11-03-16 | gaussian 96 | 44000 | 5.927618e-05 | reused |
