# N3 fp64 micro-angle follow-up

batch_size=1; float_type=fp64; JAX_ENABLE_X64=1. All 121 predictions verified complex128.
Centers: 0, 90, 200, 20, 10, 185 degrees. The repeated request for 200 degrees is deduplicated.
Each center has delta=0.0001, 0.001, 0.01, 0.1 degrees and one prediction for each +/- state.
The original input magmom dtype is retained. Serialized pair separation is recorded in input-audit.csv.
The full circle reuses the exact original 73-point S2 graph. Band 20..36 is the existing diagnostic band.
One inference per state: fp64 repeat noise is unestimated. No spectral protocol parameters are selected.

| Partition | fp32 high P (a/b/c mean) | fp64 high P (single) | fp64/fp32 |
|---|---:|---:|---:|
| onsite | 1.02979344e-08 | 6.75553439e-14 | 6.56008683e-06 |
| hopping | 1.56957645e-08 | 1.31765728e-08 | 0.839498632 |
| near-target | 8.03393876e-09 | 7.52088114e-09 | 0.936138719 |

| Center (deg) | Partition | Difference at delta=0.0001 | Difference at delta=0.1 |
|---:|---|---:|---:|
| 0 | onsite | 2.02839499e-05 | 0.0201848806 |
| 0 | hopping | 5.50236443e-06 | 0.00547523315 |
| 0 | near-target | 2.0648683e-05 | 0.0205479468 |
| 90 | onsite | 2.01357246e-05 | 0.0201725072 |
| 90 | hopping | 5.47347722e-06 | 0.00548349313 |
| 90 | near-target | 2.05052135e-05 | 0.02054265 |
| 200 | onsite | 2.05639325e-05 | 0.0201739014 |
| 200 | hopping | 5.58332945e-06 | 0.00547767572 |
| 200 | near-target | 2.09412812e-05 | 0.0205440344 |
| 20 | onsite | 2.06239856e-05 | 0.0201904505 |
| 20 | hopping | 5.60395801e-06 | 0.00548602372 |
| 20 | near-target | 2.09906634e-05 | 0.0205492471 |
| 10 | onsite | 1.98871539e-05 | 0.0201885163 |
| 10 | hopping | 5.39833389e-06 | 0.00548003855 |
| 10 | near-target | 2.02422521e-05 | 0.0205489869 |
| 185 | onsite | 2.06438198e-05 | 0.020173995 |
| 185 | hopping | 5.59522113e-06 | 0.00546783813 |
| 185 | near-target | 2.10231326e-05 | 0.0205446446 |
