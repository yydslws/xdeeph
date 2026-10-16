# CrI3 磁交换与各向异性：结论

以下主结果使用验证＋测试 392 个结构。J、K 都按 Cr 磁矩**单位方向向量**定义，单位 meV；J>0 表示铁磁，K>0 表示垂直易轴。J 是能量对 Cr 原子对方向点积的负回归系数，K 是对各 Cr 方向垂直分量平方和的负回归系数，每套几何单独拟合能量常数 E0。模型/DFT 比值的分母使用完全相同的结构集合。

结论（全部占据带）：G160 short：J1 为 DFT 的 5.705 倍，K 为 5.949 倍；B16 short：J1 为 DFT 的 6.735 倍，K 为 4.146 倍；G160 long：J1 为 DFT 的 4.832 倍，K 为 0.3817 倍；B16 long：J1 为 DFT 的 6.714 倍，K 为 -3.131 倍。

结论（仅价带）：G160 short：J1 为 DFT 的 13.67 倍，K 为 0.5329 倍；B16 short：J1 为 DFT 的 17.08 倍，K 为 -0.5843 倍；G160 long：J1 为 DFT 的 11.02 倍，K 为 0.792 倍；B16 long：J1 为 DFT 的 17.28 倍，K 为 0.24 倍。

统计解释：DFT 的 J3、K 在 bootstrap 中出现跨零，模型/DFT 的相应比值不稳定，不能仅用点估计判定 K 的倍率或易轴方向。下表保留配对比值分位数供审计，结论优先看系数本身的 95% 区间；J1 的模型偏大结论与 K 的不确定性应分开解释。

95% 区间由整套几何有放回重抽样 1000 次后，取 2.5% 和 97.5% 分位数得到；比值在同一次重抽样中用模型系数除以配对 DFT 系数。

## 全部占据带 1–280：主结果

| 来源 | 系数 | 数值 [95% 区间]（meV） | 模型/DFT [95% 区间] |
|---|---|---:|---:|
| DFT | J1 | 24.6075 [20.251, 29.2329] | 1 [1, 1] |
| DFT | J2 | 12.4603 [10.2789, 14.8644] | 1 [1, 1] |
| DFT | J3 | -2.3867 [-5.14714, 0.527297] | 1 [1, 1] |
| DFT | K | 3.25314 [-9.06775, 15.3329] | 1 [1, 1] |
| CrI3-G160-short-seed42 | J1 | 140.385 [128.08, 156.374] | 5.705 [4.8233, 6.8906] |
| CrI3-G160-short-seed42 | J2 | 11.1291 [5.94862, 16.5804] | 0.89316 [0.51501, 1.284] |
| CrI3-G160-short-seed42 | J3 | 2.8637 [-3.88297, 11.4366] | -1.1999 [-12.436, 17.649] |
| CrI3-G160-short-seed42 | K | 19.3519 [-15.403, 74.0859] | 5.9487 [-50.682, 56.622] |
| CrI3-B16-short-seed42 | J1 | 165.723 [153.124, 177.411] | 6.7347 [5.6805, 8.175] |
| CrI3-B16-short-seed42 | J2 | 1.72175 [-2.01256, 5.96806] | 0.13818 [-0.17439, 0.4477] |
| CrI3-B16-short-seed42 | J3 | 2.07758 [-3.76153, 10.7197] | -0.87048 [-10.127, 14.629] |
| CrI3-B16-short-seed42 | K | 13.4878 [-19.4216, 65.1735] | 4.1461 [-44.932, 48.051] |
| CrI3-G160-long-seed42 | J1 | 118.905 [114.749, 123.083] | 4.8321 [4.1576, 5.7331] |
| CrI3-G160-long-seed42 | J2 | 5.49161 [3.18102, 7.88323] | 0.44073 [0.28538, 0.5945] |
| CrI3-G160-long-seed42 | J3 | -4.49692 [-7.02741, -1.76986] | 1.8842 [-5.0419, 7.876] |
| CrI3-G160-long-seed42 | K | 1.24186 [-11.8659, 14.6518] | 0.38174 [-8.6796, 7.939] |
| CrI3-B16-long-seed42 | J1 | 165.207 [160.799, 169.317] | 6.7137 [5.7157, 8.118] |
| CrI3-B16-long-seed42 | J2 | -4.12441 [-6.55915, -1.76596] | -0.331 [-0.60401, -0.12441] |
| CrI3-B16-long-seed42 | J3 | -6.15837 [-8.26456, -3.76327] | 2.5803 [-10.35, 13.415] |
| CrI3-B16-long-seed42 | K | -10.1843 [-21.1523, 1.11149] | -3.1306 [-33.112, 28.51] |
## 仅价带 113–280：主结果

| 来源 | 系数 | 数值 [95% 区间]（meV） | 模型/DFT [95% 区间] |
|---|---|---:|---:|
| DFT | J1 | 5.38216 [3.50371, 7.41376] | 1 [1, 1] |
| DFT | J2 | 14.0791 [13.0717, 15.2597] | 1 [1, 1] |
| DFT | J3 | -0.00082866 [-1.27012, 1.38536] | 1 [1, 1] |
| DFT | K | 4.85085 [-0.895573, 10.3159] | 1 [1, 1] |
| CrI3-G160-short-seed42 | J1 | 73.5516 [71.3142, 76.1451] | 13.666 [10.122, 20.616] |
| CrI3-G160-short-seed42 | J2 | 13.8646 [12.676, 15.0721] | 0.98477 [0.91989, 1.0529] |
| CrI3-G160-short-seed42 | J3 | 1.2544 [-0.223913, 2.96462] | -1513.8 [-28.727, 27.517] |
| CrI3-G160-short-seed42 | K | 2.58494 [-3.6969, 8.83398] | 0.53288 [-2.1815, 2.939] |
| CrI3-B16-short-seed42 | J1 | 91.928 [89.9365, 93.9176] | 17.08 [12.567, 26.272] |
| CrI3-B16-short-seed42 | J2 | 6.71882 [5.64349, 7.87651] | 0.47722 [0.41056, 0.54219] |
| CrI3-B16-short-seed42 | J3 | 1.25361 [-0.335858, 2.8361] | -1512.8 [-28.801, 24.2] |
| CrI3-B16-short-seed42 | K | -2.83427 [-8.46888, 2.45722] | -0.58428 [-10.624, 5.2176] |
| CrI3-G160-long-seed42 | J1 | 59.3242 [57.6128, 60.965] | 11.022 [8.0625, 16.91] |
| CrI3-G160-long-seed42 | J2 | 11.0265 [10.1332, 12.0339] | 0.78318 [0.72475, 0.84807] |
| CrI3-G160-long-seed42 | J3 | -0.79827 [-1.90935, 0.535421] | 963.33 [-15.667, 23.521] |
| CrI3-G160-long-seed42 | K | 3.84194 [-1.76206, 9.20132] | 0.79201 [-1.8337, 3.2717] |
| CrI3-B16-long-seed42 | J1 | 93.0073 [91.163, 94.7397] | 17.281 [12.622, 26.508] |
| CrI3-B16-long-seed42 | J2 | 2.48773 [1.50035, 3.51561] | 0.1767 [0.11061, 0.23741] |
| CrI3-B16-long-seed42 | J3 | -1.04509 [-2.2478, 0.110569] | 1261.2 [-23.717, 30.562] |
| CrI3-B16-long-seed42 | K | 1.16403 [-3.24847, 5.37568] | 0.23996 [-3.1263, 1.7612] |

## DFT 全部 980 个结构

| 能带范围 | 系数 | 数值 [95% 区间]（meV） |
|---|---|---:|
|all_occupied|J1|26.0405 [22.7381, 29.2341]|
|all_occupied|J2|11.9365 [10.4908, 13.4714]|
|all_occupied|J3|-0.787174 [-2.63394, 1.00342]|
|all_occupied|K|2.95763 [-4.56251, 11.4709]|
|valence|J1|6.08269 [4.63183, 7.523]|
|valence|J2|13.9857 [13.3503, 14.6527]|
|valence|J3|0.722697 [-0.0476729, 1.50496]|
|valence|K|4.52219 [1.0115, 8.11427]|

95% 置信区间：以整套几何为抽样单位，有放回抽取与原集合相同数量的几何，重复 1000 次，每次重拟合 E0、J、K，再取 2.5% 和 97.5% 分位数。比值区间用同一次几何抽样中的模型系数除以 DFT 系数，保留两者相关性；抽样种子 20261016。

DFT bootstrap 分母跨零（比值不稳定）：DFT/all_980/all_occupied/J3；DFT/all_980/all_occupied/K；DFT/all_980/valence/J3；DFT/all_980/valence/K；DFT/heldout_392/all_occupied/J3；DFT/heldout_392/all_occupied/K；DFT/heldout_392/valence/J3；DFT/heldout_392/valence/K；DFT/train_588/all_occupied/J3；DFT/train_588/all_occupied/K；DFT/train_588/valence/J3；DFT/train_588/valence/K；CrI3-G160-short-seed42/heldout_392/all_occupied/J3；CrI3-G160-short-seed42/heldout_392/all_occupied/K；CrI3-G160-short-seed42/heldout_392/valence/J3；CrI3-G160-short-seed42/heldout_392/valence/K；CrI3-G160-short-seed42/train_588/all_occupied/J3；CrI3-G160-short-seed42/train_588/all_occupied/K；CrI3-G160-short-seed42/train_588/valence/J3；CrI3-G160-short-seed42/train_588/valence/K；CrI3-B16-short-seed42/heldout_392/all_occupied/J3；CrI3-B16-short-seed42/heldout_392/all_occupied/K；CrI3-B16-short-seed42/heldout_392/valence/J3；CrI3-B16-short-seed42/heldout_392/valence/K；CrI3-B16-short-seed42/train_588/all_occupied/J3；CrI3-B16-short-seed42/train_588/all_occupied/K；CrI3-B16-short-seed42/train_588/valence/J3；CrI3-B16-short-seed42/train_588/valence/K；CrI3-G160-long-seed42/heldout_392/all_occupied/J3；CrI3-G160-long-seed42/heldout_392/all_occupied/K；CrI3-G160-long-seed42/heldout_392/valence/J3；CrI3-G160-long-seed42/heldout_392/valence/K；CrI3-G160-long-seed42/train_588/all_occupied/J3；CrI3-G160-long-seed42/train_588/all_occupied/K；CrI3-G160-long-seed42/train_588/valence/J3；CrI3-G160-long-seed42/train_588/valence/K；CrI3-B16-long-seed42/heldout_392/all_occupied/J3；CrI3-B16-long-seed42/heldout_392/all_occupied/K；CrI3-B16-long-seed42/heldout_392/valence/J3；CrI3-B16-long-seed42/heldout_392/valence/K；CrI3-B16-long-seed42/train_588/all_occupied/J3；CrI3-B16-long-seed42/train_588/all_occupied/K；CrI3-B16-long-seed42/train_588/valence/J3；CrI3-B16-long-seed42/train_588/valence/K

## 能分开哪些壳层

2×2 胞中得到独立系数：J1, J2, J3, K。周期像按全部有序 (i,j,R) 累加后除以 2，每对只计一次；三个壳层分别有 12、24、12 对。检查壳层对原胞内原子对的权重矩阵是否完全相同，合并结果为 [[1], [2], [3]]。去除每套几何均值后设计矩阵秩为 4，三个 J 与 K 可独立拟合。

壳层由 100 套几何平均后的 Cr–Cr 距离确定，范围（Å）：[[4.025444819758082, 4.061454284440604], [6.991752694810734, 7.023294866798359], [8.074372077014594, 8.108695097828464]]。平均消除随机小位移对壳层判断的干扰；层法向为 [0.0, -0.0, 1.0]。

## 两种带能量算法的差异

带能量由同一个程序解 Hc=ESc，在均匀 Γ 中心 n×n×1 网格求占据本征值之和，再对 k 等权平均；全部占据带为第 1–280 条，仅价带为第 113–280 条。所有 DFT/模型共用同几何的 S；两种能量差包含最深 112 条半芯带的贡献。

| 来源 | 系数 | 仅价带−全部占据（meV） | 相对全部占据变化 |
|---|---|---:|---:|
|DFT|J1|-19.2253|-78.13%|
|DFT|J2|1.61878|12.99%|
|DFT|J3|2.38588|99.97%|
|DFT|K|1.59771|49.11%|
|CrI3-G160-short-seed42|J1|-66.8338|-47.61%|
|CrI3-G160-short-seed42|J2|2.73551|24.58%|
|CrI3-G160-short-seed42|J3|-1.6093|-56.2%|
|CrI3-G160-short-seed42|K|-16.7669|-86.64%|
|CrI3-B16-short-seed42|J1|-73.7952|-44.53%|
|CrI3-B16-short-seed42|J2|4.99706|290.2%|
|CrI3-B16-short-seed42|J3|-0.823964|-39.66%|
|CrI3-B16-short-seed42|K|-16.322|-121%|
|CrI3-G160-long-seed42|J1|-59.581|-50.11%|
|CrI3-G160-long-seed42|J2|5.53488|100.8%|
|CrI3-G160-long-seed42|J3|3.69865|82.25%|
|CrI3-G160-long-seed42|K|2.60008|209.4%|
|CrI3-B16-long-seed42|J1|-72.2001|-43.7%|
|CrI3-B16-long-seed42|J2|6.61214|160.3%|
|CrI3-B16-long-seed42|J3|5.11328|83.03%|
|CrI3-B16-long-seed42|K|11.3483|111.4%|

## 拟合定义与质量

最小二乘拟合 E=E0(几何)−Σ_s J_s Σ_对 e_i·e_j−KΣ_i(e_i·z)²，使用原始图内 Cr 的极角、方位角（度）恢复单位方向，不乘磁矩大小或 S²。每个结构集合内按几何分别减去能量与特征均值，等价于给每套几何独立 E0。

残差均方根 RMSE=√平均(E−E拟合)²，单位 meV/32 原子胞。R²=1−Σ残差²/Σ(E−同几何平均E)²，衡量固定几何下磁构型能量变化的解释程度；这里明确使用几何内 R²，避免几何能量偏移使 R² 虚高。

| 来源 | 集合 | 能带范围 | RMSE（meV/胞） | 几何内 R² |
|---|---|---|---:|---:|
|DFT|all_980|all_occupied|86.5008|0.380329|
|DFT|all_980|valence|37.4998|0.683788|
|DFT|heldout_392|all_occupied|73.1015|0.469652|
|DFT|heldout_392|valence|32.3573|0.736238|
|DFT|train_588|all_occupied|86.2512|0.332149|
|DFT|train_588|valence|36.6899|0.665259|
|CrI3-G160-short-seed42|heldout_392|all_occupied|202.062|0.644747|
|CrI3-G160-short-seed42|heldout_392|valence|36.5678|0.94547|
|CrI3-G160-short-seed42|train_588|all_occupied|598.179|0.151543|
|CrI3-G160-short-seed42|train_588|valence|54.1464|0.868654|
|CrI3-B16-short-seed42|heldout_392|all_occupied|188.043|0.735244|
|CrI3-B16-short-seed42|heldout_392|valence|34.4698|0.963545|
|CrI3-B16-short-seed42|train_588|all_occupied|523.986|0.239212|
|CrI3-B16-short-seed42|train_588|valence|41.7748|0.939229|
|CrI3-G160-long-seed42|heldout_392|all_occupied|73.2166|0.906286|
|CrI3-G160-long-seed42|heldout_392|valence|31.586|0.937831|
|CrI3-G160-long-seed42|train_588|all_occupied|120.51|0.750111|
|CrI3-G160-long-seed42|train_588|valence|33.9009|0.913491|
|CrI3-B16-long-seed42|heldout_392|all_occupied|65.7282|0.957322|
|CrI3-B16-long-seed42|heldout_392|valence|28.962|0.973788|
|CrI3-B16-long-seed42|train_588|all_occupied|100.025|0.895043|
|CrI3-B16-long-seed42|train_588|valence|32.6067|0.960963|

DFT all_980 使用全部 980 个；heldout_392 为主比较；train_588 为训练集参考，均见 fit.csv。

## 第一步检查

100 套几何、980 个结构的 S/H 块集合逐个严格相等，均为 1016 个块。S 正定通过：四点所有几何的最小本征值为 0.003929210056。正定性由空间 S 的最小本征值 >0 判断，自旋提升不改变其最小值。

四点为 [[0.0, 0.0, 0.0], [0.137, 0.219, 0.071], [0.311, 0.083, 0.193], [0.417, 0.271, 0.127]]。980 个 DFT H 的第 280/281 带直接带隙全部 >0，最小为 0.6037114474 eV；这里报告逐 k 点 CBM−VBM 的最小值，不将其称为全布里渊区间接带隙。

100 个 S 文件共 252.913 MiB，永久保留于 overlap/，包含轨道顺序已转换的 S、原子和晶格信息。

## k 网格收敛

20 个结构（完整清单 control/convergence-structures.json），DFT 和四个模型均比较 6×6 与 9×9。对各能带范围、各 J 计算 |J6−J9|/|J9|，最大为 5.5803e-05%；按超过 2% 的规则，正式使用 6×6×1。各数值见 control/k-convergence.json。

## 符号合理性

- all_980 / all_occupied：J1=26.0405 meV，符合铁磁预期。
- all_980 / all_occupied：K=2.95763 meV，符合垂直易轴预期。
- all_980 / valence：J1=6.08269 meV，符合铁磁预期。
- all_980 / valence：K=4.52219 meV，符合垂直易轴预期。
- heldout_392 / all_occupied：J1=24.6075 meV，符合铁磁预期。
- heldout_392 / all_occupied：K=3.25314 meV，符合垂直易轴预期。
- heldout_392 / valence：J1=5.38216 meV，符合铁磁预期。
- heldout_392 / valence：K=4.85085 meV，符合垂直易轴预期。

本结果是指定占据带能量的有效 J/K 拟合，不含 DFT 总能量中的双计数等项；因此不直接等同于总能量映射或实验交换常数。未训练、未做 DFT 自洽，也未对训练尺寸相同的 32 原子胞施加超胞校正。

## 模型与执行收据

- CrI3-G160-short-seed42：epoch 74，/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160/model；fp64、CPU、batch_size=1。
- CrI3-B16-short-seed42：epoch 74，/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-bessel-n16/model；fp64、CPU、batch_size=1。
- CrI3-G160-long-seed42：epoch 338，/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160-long/model；fp64、CPU、batch_size=1。
- CrI3-B16-long-seed42：epoch 338，/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-bessel-n16-long/model；fp64、CPU、batch_size=1。

全部作业不申请 GPU，排除 qdd10nb24a01g1。每阶段先用 8 核/32G/4 小时试点，再依据试点峰值 ×1.5 申请资源（调度粒度向上取整）；Slurm 数组没有并发百分比限制。集群仅有 gpu 命名分区，作业 AllocTRES 为 CPU/内存，无 GPU。原始模型 H 使用节点本地 scratch，完成带能量即删除；audit-one-structure/ 仅保留一个结构、一个模型原始输出。完整作业号、耗时、峰值与输入保护 SHA256 前后核对见 completion.json。
