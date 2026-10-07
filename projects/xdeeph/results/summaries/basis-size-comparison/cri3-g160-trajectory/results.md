# CrI3 Gaussian 160: one-run training trajectory

Five measured checkpoints from one independently rerun long-budget execution. se-taylor-v1, eight-point arithmetic aggregation, fixed-|m| geometry and full Hamiltonian are unchanged. Validation MAE comes from the exact retained epoch, not the best MAE of the whole run. No accuracy gate filters checkpoint measurement.

The configured long scheduler budget is 202000; horizontal-axis steps are actual optimizer counters. The original run also stopped before exactly 202000 updates under its unchanged stopping policy. checkpoint-inventory.json records whether the last selected checkpoint is the final logged epoch.

| Step | Epoch | MAE | R mean | S mean | DTR mean | Zero-repeat mean |
|---:|---:|---:|---:|---:|---:|---:|
| 39396 | 67 | 2.231464e-04 | 2.229251e-04 | 8.123699e-02 | 2.744927e-03 | 1.255293e-04 |
| 78792 | 134 | 1.447107e-04 | 2.075826e-04 | 8.120934e-02 | 2.556066e-03 | 1.185254e-04 |
| 118188 | 201 | 8.876591e-05 | 2.086736e-04 | 8.119517e-02 | 2.570377e-03 | 1.088387e-04 |
| 157584 | 268 | 5.639802e-05 | 2.108421e-04 | 8.113158e-02 | 2.599759e-03 | 1.154657e-04 |
| 198744 | 338 | 4.800886e-05 | 2.002957e-04 | 8.115791e-02 | 2.467681e-03 | 1.134295e-04 |

MAE decreases in 4/4 measured checkpoint intervals. This does not establish monotonic behavior between sampled checkpoints.

The five sampled R points do not demonstrate a fall followed by a late rise.

| Interval | MAE change | R change | S change | DTR change | Zero-repeat change | R increases | DTR increases |
|---|---:|---:|---:|---:|---:|---:|---:|
| 39396 to 78792 | -35.15% | -6.88% | -0.03% | -6.88% | -5.58% | 2/8 | 2/8 |
| 78792 to 118188 | -38.66% | +0.53% | -0.02% | +0.56% | -8.17% | 4/8 | 4/8 |
| 118188 to 157584 | -36.46% | +1.04% | -0.08% | +1.14% | +6.09% | 3/8 | 3/8 |
| 157584 to 198744 | -14.87% | -5.00% | +0.03% | -5.08% | -1.76% | 2/8 | 2/8 |

MAE falls while DTR rises in 2/4 sampled intervals. The table specifies the interval bounds and the eight-direction support; onset cannot be localized more finely.

Zero-repeat is the maximum repeat difference norm per structure, shared by its two tangent directions. It is four independent structure diagnostics, not eight independent repeats. It is never subtracted from R or used to modify DTR.

Across measured structure/direction points, R/zero-repeat ranges from 1.551 to 2.179. The raw tables and diagnostic curve permit direct comparison of changes; these five checkpoints alone cannot exclude all numerical contributions or establish physical high-order directional nonlinearity.

This experiment measures one seed and four structures for G160 only. Residual growth and any sampled reversal are descriptive observations. No claim about other basis sizes, a universal training law or physical nonlinearity is made.
