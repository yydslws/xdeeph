NiBr2 wide模型/seed/checkpoint共36个；交换/onsite测量共32个checkpoint。全部新推理为N3 fp64、bs1、float64磁矩，旧结果与HANDOFF保持不变。

综合选择为MAE、DTR、|价带交换比值−1|等权平均组内排名；并列及Pareto点保留。Br/Ni onsite gap为共享一阶Huber权重下的J13误差贡献，原始单位（推断为eV）。Spearman按每条轨迹分别计算，epoch之间相关，p值仅作描述。

### NiBr2-G96-long-seed43

三指标综合最好epoch：660

![epoch metrics](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report/NiBr2-G96-long-seed43.png)

| epoch | MAE | DTR | valence ratio | Br onsite gap | Ni onsite gap | best |
|---:|---:|---:|---:|---:|---:|---|
| 66 | 0.000264058 | 0.000145582 | 0.0137414 | 0.0423556 | 0.125977 |  |
| 132 | 0.000164745 | 0.000135812 | 0.249197 | 0.0922209 | -0.202378 |  |
| 198 | 0.000147906 | 0.000160458 | 0.311083 | 0.0836432 | -0.100058 |  |
| 264 | 0.00011047 | 0.000369506 | -0.0743575 | 0.0809931 | 0.184651 |  |
| 330 | 9.00357e-05 | 0.000203716 | 0.0637235 | 0.057876 | 0.159202 |  |
| 396 | 7.2589e-05 | 0.000175056 | 0.332814 | 0.0483401 | 0.0591404 |  |
| 462 | 5.30865e-05 | 0.000174315 | 0.376517 | 0.0371087 | 0.073653 |  |
| 528 | 3.98373e-05 | 0.000174708 | 0.446765 | 0.0251033 | 0.0839965 |  |
| 594 | 3.32406e-05 | 0.000170563 | 0.56178 | 0.0192658 | 0.0481298 |  |
| 658 | 3.17185e-05 | 0.000168641 | 0.554319 | 0.0190572 | 0.0500868 |  |
| 660 | 3.17221e-05 | 0.000168319 | 0.558404 | 0.0190238 | 0.0482755 | yes |



| metric A | metric B | Spearman rho | n |
|---|---|---:|---:|
| DTR | validation_mae | -0.24545 | 11 |
| DTR | valence_exchange_ratio | -0.12727 | 11 |
| DTR | Br_onsite_gap | -0.018182 | 11 |
| DTR | Ni_onsite_gap | 0.69091 | 11 |
| validation_mae | valence_exchange_ratio | -0.86364 | 11 |
| validation_mae | Br_onsite_gap | 0.85455 | 11 |
| validation_mae | Ni_onsite_gap | 0.12727 | 11 |
| valence_exchange_ratio | Br_onsite_gap | -0.79091 | 11 |
| valence_exchange_ratio | Ni_onsite_gap | -0.50909 | 11 |
| Br_onsite_gap | Ni_onsite_gap | 0 | 11 |



### NiBr2-G96-long-seed44

三指标综合最好epoch：659

![epoch metrics](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report/NiBr2-G96-long-seed44.png)

| epoch | MAE | DTR | valence ratio | Br onsite gap | Ni onsite gap | best |
|---:|---:|---:|---:|---:|---:|---|
| 66 | 0.000259025 | 0.000324548 | 1.19717 | 0.0300524 | -0.356833 |  |
| 132 | 0.000193537 | 0.000178412 | 0.0442274 | 0.0180463 | 0.313715 |  |
| 198 | 0.000140167 | 0.000214784 | 1.65727 | 0.0027467 | -0.666495 |  |
| 264 | 0.000112366 | 0.000157244 | 0.732989 | 0.0128097 | -0.0320147 |  |
| 330 | 8.59607e-05 | 0.000154274 | 0.913075 | 0.00482516 | -0.131614 |  |
| 396 | 6.72276e-05 | 0.000151475 | 0.558693 | 0.0116516 | 0.116061 |  |
| 462 | 5.11217e-05 | 0.000135532 | 0.604294 | 0.0111847 | 0.0420109 |  |
| 528 | 3.90355e-05 | 0.000133105 | 0.631704 | 0.0112441 | 0.0477006 |  |
| 594 | 3.27959e-05 | 0.000132649 | 0.685852 | 0.00977499 | 0.0306453 |  |
| 659 | 3.13103e-05 | 0.000132498 | 0.670441 | 0.00984334 | 0.0384334 | yes |
| 660 | 3.13295e-05 | 0.000132538 | 0.669397 | 0.00981798 | 0.0398549 |  |



| metric A | metric B | Spearman rho | n |
|---|---|---:|---:|
| DTR | validation_mae | 0.99091 | 11 |
| DTR | valence_exchange_ratio | 0.36364 | 11 |
| DTR | Br_onsite_gap | 0.35455 | 11 |
| DTR | Ni_onsite_gap | -0.37273 | 11 |
| validation_mae | valence_exchange_ratio | 0.27273 | 11 |
| validation_mae | Br_onsite_gap | 0.43636 | 11 |
| validation_mae | Ni_onsite_gap | -0.28182 | 11 |
| valence_exchange_ratio | Br_onsite_gap | -0.38182 | 11 |
| valence_exchange_ratio | Ni_onsite_gap | -0.99091 | 11 |
| Br_onsite_gap | Ni_onsite_gap | 0.39091 | 11 |



### NiBr2-existing-G96

三指标综合最好epoch：533

![epoch metrics](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report/NiBr2-existing-G96.png)

| epoch | MAE | DTR | valence ratio | Br onsite gap | Ni onsite gap | best |
|---:|---:|---:|---:|---:|---:|---|
| 147 | 0.000159047 | 0.00122717 | 0.900147 | -0.0326792 | 0.0540788 |  |
| 267 | 0.000121804 | 0.000408533 | 0.555017 | -0.0155197 | 0.228746 |  |
| 400 | 6.97612e-05 | 0.00026105 | 0.687235 | -0.000540433 | 0.0450905 |  |
| 533 | 3.83513e-05 | 0.000242504 | 0.712523 | 0.00396058 | 0.0154409 | yes |
| 661 | 3.07905e-05 | 0.000262416 | 0.676284 | 0.00608242 | 0.0432939 |  |



| metric A | metric B | Spearman rho | n |
|---|---|---:|---:|
| DTR | validation_mae | 0.7 | 5 |
| DTR | valence_exchange_ratio | 0 | 5 |
| DTR | Br_onsite_gap | -0.7 | 5 |
| DTR | Ni_onsite_gap | 0.8 | 5 |
| validation_mae | valence_exchange_ratio | 0.3 | 5 |
| validation_mae | Br_onsite_gap | -1 | 5 |
| validation_mae | Ni_onsite_gap | 0.8 | 5 |
| valence_exchange_ratio | Br_onsite_gap | -0.3 | 5 |
| valence_exchange_ratio | Ni_onsite_gap | -0.3 | 5 |
| Br_onsite_gap | Ni_onsite_gap | -0.8 | 5 |



### NiBr2-existing-G128

三指标综合最好epoch：267

![epoch metrics](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report/NiBr2-existing-G128.png)

| epoch | MAE | DTR | valence ratio | Br onsite gap | Ni onsite gap | best |
|---:|---:|---:|---:|---:|---:|---|
| 147 | 0.000178961 | 0.000245901 | 0.707394 | 0.00353925 | -0.0290969 |  |
| 267 | 0.0001055 | 0.000289427 | 0.717556 | 0.0151151 | -0.0824738 | yes |
| 400 | 7.33274e-05 | 0.000310638 | 0.477922 | 0.0188795 | 0.108221 |  |
| 533 | 3.95302e-05 | 0.000389099 | 0.64307 | 0.0162352 | 0.00995489 |  |
| 661 | 3.26882e-05 | 0.000393669 | 0.610751 | 0.0164682 | 0.045083 |  |



| metric A | metric B | Spearman rho | n |
|---|---|---:|---:|
| DTR | validation_mae | -1 | 5 |
| DTR | valence_exchange_ratio | -0.6 | 5 |
| DTR | Br_onsite_gap | 0.7 | 5 |
| DTR | Ni_onsite_gap | 0.6 | 5 |
| validation_mae | valence_exchange_ratio | 0.6 | 5 |
| validation_mae | Br_onsite_gap | -0.7 | 5 |
| validation_mae | Ni_onsite_gap | -0.6 | 5 |
| valence_exchange_ratio | Br_onsite_gap | -0.9 | 5 |
| valence_exchange_ratio | Ni_onsite_gap | -1 | 5 |
| Br_onsite_gap | Ni_onsite_gap | 0.9 | 5 |



已有CrI3轨迹没有overlap S，无法提供价带交换比值及三指标最优。其他已有seed轨迹的未测checkpoint保持缺失标记，见existing-trajectory-inventory目录。
