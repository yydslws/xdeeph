# xDeepH v3 Results

Generated from the read-only training indexes and final smoothness reports.

## CrI3

Protocol: legacy tangent window; all 8/8 tangent points must have SNR >= 10

### Smoothness-complete models

| Directional Taylor rank | model | Hamiltonian Prediction Error | best step | Directional Taylor Residual | Magnetic Response Gain | Radial Taylor Residual (diagnostic) | SE full | SE onsite | SE nearest | reliable tangent points | rank eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | irreps-wide | 8.686546000e-05 | 43660 | 2.817811977e-03 | 3.592861947e+00 | 8.392709393e-02 | 2.985423929e-02 | 3.146304741e-02 | 2.658146218e-01 | 8 | true |
| 8 | wide-blocks-5 | 8.267267000e-05 | 43660 | 3.283858129e-03 | 4.009832969e+00 | 4.485774992e-02 | 1.714182206e-02 | 1.755071863e-02 | 2.719135284e-01 | 8 | true |
| 1 | wide-batch-4 | 8.375276000e-05 | 43950 | 2.116306494e-03 | 3.553968646e+00 | 1.315689046e-01 | 4.526717253e-02 | 5.418285649e-02 | 1.731799829e-01 | 8 | true |

### All indexed training runs

| run | stage | index status | current job | scheduler state | Hamiltonian Prediction Error | best step | Directional Taylor Residual | Magnetic Response Gain | Directional Taylor rank |
|---|---|---|---|---|---|---|---|---|---|
| baseline | backbone | done | -- | -- | 1.001869000e-04 | 43660 | -- | -- | -- |
| irreps-wide | backbone | done | -- | -- | 8.686546000e-05 | 43660 | 2.817811977e-03 | 3.592861947e+00 | 6 |
| irreps-medium-wide | backbone | done | -- | -- | 9.225369000e-05 | 43660 | -- | -- | -- |
| blocks-5 | backbone | done | -- | -- | 9.289257000e-05 | 43660 | -- | -- | -- |
| batch-4 | backbone | done | -- | -- | 9.390906000e-05 | 43950 | -- | -- | -- |
| wide-blocks-5 | backbone | done | -- | -- | 8.267267000e-05 | 43660 | 3.283858129e-03 | 4.009832969e+00 | 8 |
| wide-batch-4 | backbone | done | -- | -- | 8.375276000e-05 | 43950 | 2.116306494e-03 | 3.553968646e+00 | 1 |
| basis-gaussian-c1 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-gaussian-c2 | basis-short | done | -- | -- | 8.234003000e-05 | 43660 | -- | -- | -- |
| basis-gaussian-c3 | basis-short | done | -- | -- | 8.213123000e-05 | 43660 | -- | -- | -- |
| basis-gaussian-c6 | basis-short | done | -- | -- | 8.205951000e-05 | 43660 | -- | -- | -- |
| basis-bessel-c0p5 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-bessel-c1 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-bessel-c2 | basis-short | done | -- | -- | 8.512860000e-05 | 43660 | -- | -- | -- |
| basis-bessel-c3 | basis-short | done | -- | -- | 8.483982000e-05 | 43660 | -- | -- | -- |
| basis-bessel-c4 | basis-short | done | -- | -- | 8.321677000e-05 | 43660 | -- | -- | -- |
| wide-blocks-5-long | long | running | 13938 | -- | -- | -- | -- | -- | -- |
| wide-batch-4-long | long | running | 13939 | -- | -- | -- | -- | -- | -- |
| basis-bessel-c2-long | long | pending | -- | -- | -- | -- | -- | -- | -- |
| basis-gaussian-c3-long | long | pending | -- | -- | -- | -- | -- | -- | -- |

## NiBr2

Protocol: fixed 5/10/20 degree tangent rotations; rank requires >= 7/8 tangent points with SNR >= 10

### Smoothness-complete models

| Directional Taylor rank | model | Hamiltonian Prediction Error | best step | Directional Taylor Residual | Magnetic Response Gain | Radial Taylor Residual (diagnostic) | SE full | SE onsite | SE nearest | reliable tangent points | rank eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|

### All indexed training runs

| run | stage | index status | current job | scheduler state | Hamiltonian Prediction Error | best step | Directional Taylor Residual | Magnetic Response Gain | Directional Taylor rank |
|---|---|---|---|---|---|---|---|---|---|
| baseline | backbone | done | -- | -- | 8.216071000e-05 | 42900 | -- | -- | -- |
| irreps-wide | backbone | done | -- | -- | 7.185743000e-05 | 42900 | -- | -- | -- |
| blocks-2 | backbone | done | -- | -- | 8.341757000e-05 | 42900 | -- | -- | -- |
| irreps-add-l6 | backbone | done | -- | -- | 8.575347000e-05 | 42900 | -- | -- | -- |
| irreps-add-l6-4 | backbone | done | -- | -- | 8.580193000e-05 | 42900 | -- | -- | -- |
| dropout-0p05 | backbone | done | -- | -- | 8.382885000e-05 | 42900 | -- | -- | -- |
| wide-lr-2p5e-4 | backbone | done | -- | -- | 6.087712000e-05 | 42900 | -- | -- | -- |
| basis-gaussian-c1 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-gaussian-c2 | basis-short | done | -- | -- | 5.613246000e-05 | 42900 | -- | -- | -- |
| basis-gaussian-c3 | basis-short | done | -- | -- | 5.819885000e-05 | 42900 | -- | -- | -- |
| basis-gaussian-c6 | basis-short | done | -- | -- | 7.468308000e-05 | 42900 | -- | -- | -- |
| basis-bessel-c0p5 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-bessel-c1 | basis-short | failed | -- | -- | -- | -- | -- | -- | -- |
| basis-bessel-c2 | basis-short | done | -- | -- | 5.675083000e-05 | 42900 | -- | -- | -- |
| basis-bessel-c3 | basis-short | done | -- | -- | 5.373449000e-05 | 42900 | -- | -- | -- |
| basis-bessel-c4 | basis-short | done | -- | -- | 5.539935000e-05 | 42900 | -- | -- | -- |
| wide-lr-2p5e-4-long | long | running | 13940 | -- | -- | -- | -- | -- | -- |
| wide-irreps-long | long | pending | 13941 | -- | -- | -- | -- | -- | -- |

## Notes

- Empty metric fields mean the run failed, is pending, or has not reached a completed evaluation; they are not zero.
- `val_mae` is Hamiltonian Prediction Error (lower is better). `se_tangent` is Directional Taylor Residual and the only ranking metric (lower is better).
- `s_radial` is Magnetic Response Gain, a descriptive response strength; it has no universal better/worse direction and is never ranked.
- `se_radial` is retained as a radial Taylor residual diagnostic, distinct from `s_radial`.
- The four current long-training Slurm jobs are recorded independently from stale historical job ids in the training indexes.
