# A3 fp64 DTR comparison

Protocol: `se-taylor-v1-fp64`; inference: N3, batch_size=1, JAX_ENABLE_X64=1.
Original se-taylor-v1 inputs and score_structure are reused; validation MAE is the retained training value.
Ranking/Pareto use all six candidates within material x stage x budget, with no MAE gate.
DTR is the mean of eight normalized residuals. Model R ratio is mean(R_fp64)/mean(R_fp32) over the same eight directions; individual ratios are in directions.csv.

| Material | Stage / budget | MAE ranking | fp32 DTR ranking | fp64 DTR ranking | fp32 Pareto | fp64 Pareto |
|---|---|---|---|---|---|---|
| CrI3 | short / 44000 | G96, B16, G160, G128, B12, B20 | G160, B12, G96, G128, B20, B16 | G128, B20, G160, G96, B16, B12 | G96, G160 | G96, G128, G160 |
| CrI3 | long / 202000 | G160, B16, B20, B12, G96, G128 | B12, G160, G96, B16, G128, B20 | G96, G160, B12, G128, B16, B20 | G160, B12 | G96, G160 |
| NiBr2 | short / 44000 | G96, G128, G160, B20, B16, B12 | G128, B20, G160, B16, G96, B12 | G128, B12, B20, B16, G96, G160 | G96, G128 | G96, G128 |
| NiBr2 | long / 202000 | B20, B16, G160, G96, G128, B12 | B20, G96, G160, G128, B12, B16 | B16, B20, G96, G128, G160, B12 | B20 | B16, B20 |

| Material | Model | Stage | DTR fp32 | DTR fp64 | R64/R32 |
|---|---|---|---:|---:|---:|
| CrI3 | G96 | short | 0.00323619922 | 2.13943925e-05 | 0.00659032107 |
| CrI3 | G128 | short | 0.00328658415 | 1.38905301e-05 | 0.00422523869 |
| CrI3 | G160 | short | 0.00227621376 | 1.5783497e-05 | 0.00692759331 |
| CrI3 | B12 | short | 0.00276901449 | 2.70994772e-05 | 0.0097403467 |
| CrI3 | B16 | short | 0.00354366321 | 2.45907043e-05 | 0.00691051189 |
| CrI3 | B20 | short | 0.00334457459 | 1.52667121e-05 | 0.00456083837 |
| CrI3 | G96 | long | 0.00286771772 | 4.83540548e-05 | 0.0167897352 |
| CrI3 | G128 | long | 0.00332746466 | 9.93209886e-05 | 0.0298223485 |
| CrI3 | G160 | long | 0.00255715544 | 7.94757998e-05 | 0.0310041968 |
| CrI3 | B12 | long | 0.00229268662 | 8.48852242e-05 | 0.0369099296 |
| CrI3 | B16 | long | 0.00316161323 | 0.000138217851 | 0.0436617344 |
| CrI3 | B20 | long | 0.00354662415 | 0.000155715956 | 0.0438712764 |
| NiBr2 | G96 | short | 0.000839628618 | 0.000171308613 | 0.204033666 |
| NiBr2 | G128 | short | 0.000241534325 | 0.00012377565 | 0.512467189 |
| NiBr2 | G160 | short | 0.000296980922 | 0.000174685816 | 0.588232731 |
| NiBr2 | B12 | short | 0.00464146059 | 0.00012894057 | 0.0277816477 |
| NiBr2 | B16 | short | 0.000685311488 | 0.000160177506 | 0.2337387 |
| NiBr2 | B20 | short | 0.000278640012 | 0.000157267682 | 0.564441863 |
| NiBr2 | G96 | long | 0.000232767569 | 0.000196125648 | 0.842586191 |
| NiBr2 | G128 | long | 0.000393937294 | 0.000282518086 | 0.717143981 |
| NiBr2 | G160 | long | 0.000317633581 | 0.000304014524 | 0.957122178 |
| NiBr2 | B12 | long | 0.000419070744 | 0.000376829129 | 0.899194308 |
| NiBr2 | B16 | long | 0.000562791332 | 0.000144355258 | 0.256513408 |
| NiBr2 | B20 | long | 0.000219654722 | 0.000165345336 | 0.752753605 |

| Material | Pair | MAE change % | fp32 DTR change % | fp64 DTR change % |
|---|---|---:|---:|---:|
| CrI3 | G96 | -39.7755 | -11.3862 | 126.0127 |
| CrI3 | G128 | -39.9662 | 1.2439 | 615.0266 |
| CrI3 | G160 | -42.0187 | 12.3425 | 403.5373 |
| CrI3 | B12 | -42.1078 | -17.2021 | 213.2357 |
| CrI3 | B16 | -41.5487 | -10.7812 | 462.0736 |
| CrI3 | B20 | -42.5822 | 6.0411 | 919.9705 |
| NiBr2 | G96 | -47.7491 | -72.2773 | 14.4867 |
| NiBr2 | G128 | -50.4340 | 63.0979 | 128.2501 |
| NiBr2 | G160 | -54.5223 | 6.9542 | 74.0350 |
| NiBr2 | B12 | -57.9924 | -90.9711 | 192.2502 |
| NiBr2 | B16 | -59.9530 | -17.8780 | -9.8779 |
| NiBr2 | B20 | -60.4662 | -21.1690 | 5.1362 |
