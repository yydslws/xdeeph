# CrI3 J 误差分解：结论

**流程核对通过。** 本次沿用原 CrI3 J 实验的 config 模板、infer_runner、batch_size=1、fp64 CPU 推理和 HDF5 解码方法；a 口径定义为有效 mask 内复数矩阵元误差绝对值的平均。196 个共有测试结构的逐结构与整体 MAE 与 accuracy-vs-paper 相符；原审计结构也重新推理并核对。数值见下表与 consistency.csv。

J1 误差闭合定义为各类一阶能量贡献拟合出的 ΔJ1 之和，除以真实带能量差拟合出的 ΔJ1；接近 1 表示一阶分解能解释交换误差。替换后 J1/DFT 使用同一组结构的 DFT 拟合作分母。

- **CrI3-G160-short-seed42**：按两种能带范围的 |ΔJ1| 合计排序，前两类为 `I_onsite_p__scalar`、`I_onsite_s__scalar`。全部占据：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=2.787，消去超额 J1 的 62%；仅价带：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=4.299，消去超额 J1 的 74%。
- **CrI3-B16-short-seed42**：按两种能带范围的 |ΔJ1| 合计排序，前两类为 `I_onsite_p__scalar`、`I_onsite_s__scalar`。全部占据：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=2.698，消去超额 J1 的 70.4%；仅价带：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=4.199，消去超额 J1 的 80.1%。
- **CrI3-G160-long-seed42**：按两种能带范围的 |ΔJ1| 合计排序，前两类为 `I_onsite_p__scalar`、`Cr_onsite_d__scalar`。全部占据：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=2.738，消去超额 J1 的 54.7%；仅价带：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=1.462，消去超额 J1 的 95.4%。
- **CrI3-B16-long-seed42**：按两种能带范围的 |ΔJ1| 合计排序，前两类为 `I_onsite_p__scalar`、`I_onsite_s__scalar`。全部占据：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=2.553，消去超额 J1 的 72.8%；仅价带：一阶 J1 误差/真实 J1 误差=1；替换两类后 J1/DFT=4.019，消去超额 J1 的 81.5%。

以上排名使用单类一阶贡献回归出的 ΔJ1，单位 meV，方向向量归一化；正值表示该类使模型 J1 比 DFT 更大。直接替换保留其余模型 H，把选中类别的误差置零，再完整求解广义本征值。替换消去比例=(原模型 J1−替换后 J1)/(原模型 J1−DFT J1)，这是因果干预检验，不假设一阶近似精确。

## 与 NiBr2 的比较

NiBr2 的修正版分解在七个模型上均通过 0.8–1.2 的 J 闭合门槛，主要项是 Ni onsite 价轨道和 Br onsite，半芯贡献修正后很小；其 DFT J13 为负，正的误差贡献使 J 向零移动，因而模型 |J| 偏小。CrI3 的 DFT J1 为正，模型 J1 偏大，是否同样由 onsite 主导应看本报告的有符号 ΔJ1 和直接替换，而不能因总 MAE 小或误差相关性高预设来源。NiBr2 当时使用 Huber 和按结构 bootstrap，本次严格沿用 CrI3 原实验的普通最小二乘、每几何独立 E0 和按几何 bootstrap，两者数值不直接相减。

## 流程一致性

|模型|共有测试结构|本次 MAE (meV)|accuracy a (meV)|逐结构最大差 (meV)|
|---|---:|---:|---:|---:|
|CrI3-G160-short-seed42|196|0.07788839036|0.07788839036|0|
|CrI3-B16-short-seed42|196|0.07750129775|0.07750129775|0|
|CrI3-G160-long-seed42|196|0.04494174381|0.04494174381|0|
|CrI3-B16-long-seed42|196|0.04517829398|0.04517829398|0|

## 主要类别的有符号贡献

ΔJ1 是对单类一阶能量贡献拟合得到的交换系数；正值使模型偏大，负值抵消偏大。下表列出每个模型排名前两类，完整分类以及 J2/J3/K 见 bin-fits.csv。图展示按全部模型和窗口 |ΔJ1| 合计排名的前九类，其余类别有符号求和并以同批几何 bootstrap 计算区间；该合计不表示这些项彼此同源。

|模型|窗口|类别|ΔJ1 [95% CI] (meV)|真实总 ΔJ1 (meV)|
|---|---|---|---:|---:|
|CrI3-G160-short-seed42|all_occupied|I_onsite_p__scalar|49.329 [48.304, 50.335]|115.78|
|CrI3-G160-short-seed42|all_occupied|I_onsite_s__scalar|22.479 [21.991, 22.97]|115.78|
|CrI3-G160-short-seed42|valence|I_onsite_p__scalar|49.278 [48.255, 50.284]|68.169|
|CrI3-G160-short-seed42|valence|I_onsite_s__scalar|1.1297 [1.105, 1.1557]|68.169|
|CrI3-B16-short-seed42|all_occupied|I_onsite_p__scalar|67.819 [66.826, 68.746]|141.12|
|CrI3-B16-short-seed42|all_occupied|I_onsite_s__scalar|31.501 [31.046, 31.95]|141.12|
|CrI3-B16-short-seed42|valence|I_onsite_p__scalar|67.752 [66.761, 68.678]|86.546|
|CrI3-B16-short-seed42|valence|I_onsite_s__scalar|1.5733 [1.5513, 1.5955]|86.546|
|CrI3-G160-long-seed42|all_occupied|I_onsite_p__scalar|36.683 [35.308, 37.84]|94.298|
|CrI3-G160-long-seed42|all_occupied|Cr_onsite_d__scalar|14.861 [14.174, 15.488]|94.298|
|CrI3-G160-long-seed42|valence|I_onsite_p__scalar|36.644 [35.27, 37.8]|53.942|
|CrI3-G160-long-seed42|valence|Cr_onsite_d__scalar|14.813 [14.128, 15.437]|53.942|
|CrI3-B16-long-seed42|all_occupied|I_onsite_p__scalar|69.823 [68.429, 71.13]|140.6|
|CrI3-B16-long-seed42|all_occupied|I_onsite_s__scalar|32.564 [31.921, 33.176]|140.6|
|CrI3-B16-long-seed42|valence|I_onsite_p__scalar|69.754 [68.361, 71.06]|87.625|
|CrI3-B16-long-seed42|valence|I_onsite_s__scalar|1.6226 [1.5941, 1.6518]|87.625|

原审计样本 CrI3-G160-short-seed42 / 100_1：逐元最大 |ΔH|=0 eV。

未发现需更改原 J 流程的差异，因此旧实验和原 J 数值保持只读。本次再算的带能量与旧值差异列在 closure.csv 的 old_error_difference_eV，最大值见下表。

## 分解与闭合怎么算

固定 S，对 DFT 广义本征问题 Hc=ESc 求 S 归一化本征矢（C†SC=I），构造 P=C窗口 C窗口†。一阶带能量差为 k 平均的 Tr(P·δH)，两种窗口分别使用 1–280、113–280 条带，同一 6×6×1 网格。密度矩阵直接作用在非正交 AO 基中，不额外乘 S；矩阵元收缩与 Bloch 空间迹逐 k 对照，误差和 S 正交性保存在 closure.csv。

每个原子对 2n×2m 自旋块写成标量部分 I₂⊗(δH↑↑+δH↓↓)/2 和剩余自旋部分；二者严格相加回 δH。 onsite 按 s-s、p-p、d-d 分为 s/p/d；sp、sd、pd 交叉项分别单列且包含两个方向。非 onsite 按 Cr–I、I–I、Cr–Cr 跳跃分；周期自身像归跳跃。分类互不重复并覆盖全部矩阵元，轨道顺序为图中顺序，s=前3，p=接6，d=剩余5或10。

逐结构闭合比=各类一阶贡献和/真实模型−DFT 带能量；分母接近零时不使用该比值。整体同时给出总和比值、扣除各几何均值后的回归斜率和余项相对范数，后者=||真实误差−一阶和||/||真实误差||。J1 闭合=一阶总贡献拟合的 ΔJ1/真实带能量误差拟合的 ΔJ1；0.8–1.2 仅作与 NiBr2 一致的诊断门槛，不作为中止条件。

|模型|窗口|总和比值|几何内斜率|几何内余项相对范数|J1 闭合 [95% CI]|旧能量误差最大差(eV)|
|---|---|---:|---:|---:|---:|---:|
|CrI3-G160-short-seed42|all_occupied|0.97577|1.004|0.0074689|1.0002 [0.99886, 1.0015]|4.547e-12|
|CrI3-G160-short-seed42|valence|0.96883|1.0002|0.00071991|1.0001 [1, 1.0002]|1.137e-12|
|CrI3-B16-short-seed42|all_occupied|0.81394|1.0045|0.0088737|1.0004 [0.99894, 1.0019]|4.547e-12|
|CrI3-B16-short-seed42|valence|0.9711|1.0001|0.00061554|1.0001 [1, 1.0002]|1.137e-12|
|CrI3-G160-long-seed42|all_occupied|0.98582|1.0001|0.00032411|1 [1, 1.0001]|5.457e-12|
|CrI3-G160-long-seed42|valence|0.8225|1.0001|0.00037376|1.0001 [1, 1.0001]|1.137e-12|
|CrI3-B16-long-seed42|all_occupied|0.98471|0.99996|0.00056361|1 [0.99995, 1.0001]|4.547e-12|
|CrI3-B16-long-seed42|valence|0.97761|0.99999|0.00045703|1 [0.99994, 1.0001]|1.137e-12|

各组 J1 闭合均在 0.8–1.2 内；逐结构能量闭合仍以 closure.csv 为准。

## 直接替换验证

|模型|窗口|替换类别|原模型 J1|DFT J1|替换后 J1 [95% CI] (meV)|替换后/DFT|消去超额比例|
|---|---|---:|---:|---:|---:|---:|
|CrI3-G160-short-seed42|all_occupied|I_onsite_p__scalar|140.39|24.607|91.053 [78.774, 106.86]|3.7002|0.4261|
|CrI3-G160-short-seed42|all_occupied|I_onsite_s__scalar|140.39|24.607|117.9 [105.79, 133.96]|4.7914|0.19417|
|CrI3-G160-short-seed42|all_occupied|I_onsite_p__scalar+I_onsite_s__scalar|140.39|24.607|68.572 [56.277, 83.945]|2.7866|0.62027|
|CrI3-G160-short-seed42|valence|I_onsite_p__scalar|73.552|5.3822|24.27 [22.235, 26.713]|4.5093|0.72293|
|CrI3-G160-short-seed42|valence|I_onsite_s__scalar|73.552|5.3822|72.422 [70.204, 75.006]|13.456|0.016573|
|CrI3-G160-short-seed42|valence|I_onsite_p__scalar+I_onsite_s__scalar|73.552|5.3822|23.139 [21.1, 25.564]|4.2993|0.73951|
|CrI3-B16-short-seed42|all_occupied|I_onsite_p__scalar|165.72|24.607|97.903 [85.147, 109.7]|3.9786|0.4806|
|CrI3-B16-short-seed42|all_occupied|I_onsite_s__scalar|165.72|24.607|134.22 [121.56, 145.82]|5.4545|0.22323|
|CrI3-B16-short-seed42|all_occupied|I_onsite_p__scalar+I_onsite_s__scalar|165.72|24.607|66.401 [53.5, 78.339]|2.6984|0.70383|
|CrI3-B16-short-seed42|valence|I_onsite_p__scalar|91.928|5.3822|24.174 [22.326, 26.25]|4.4916|0.78286|
|CrI3-B16-short-seed42|valence|I_onsite_s__scalar|91.928|5.3822|90.355 [88.383, 92.339]|16.788|0.018176|
|CrI3-B16-short-seed42|valence|I_onsite_p__scalar+I_onsite_s__scalar|91.928|5.3822|22.601 [20.754, 24.693]|4.1992|0.80105|
|CrI3-G160-long-seed42|all_occupied|I_onsite_p__scalar|118.91|24.607|82.224 [77.835, 86.608]|3.3414|0.38899|
|CrI3-G160-long-seed42|all_occupied|Cr_onsite_d__scalar|118.91|24.607|104.04 [99.81, 108.21]|4.2282|0.1576|
|CrI3-G160-long-seed42|all_occupied|I_onsite_p__scalar+Cr_onsite_d__scalar|118.91|24.607|67.363 [63.053, 71.801]|2.7375|0.54659|
|CrI3-G160-long-seed42|valence|I_onsite_p__scalar|59.324|5.3822|22.682 [21.083, 24.408]|4.2143|0.67929|
|CrI3-G160-long-seed42|valence|Cr_onsite_d__scalar|59.324|5.3822|44.512 [42.749, 46.265]|8.2702|0.2746|
|CrI3-G160-long-seed42|valence|I_onsite_p__scalar+Cr_onsite_d__scalar|59.324|5.3822|7.8696 [6.0285, 9.8384]|1.4622|0.95389|
|CrI3-B16-long-seed42|all_occupied|I_onsite_p__scalar|165.21|24.607|95.382 [91.233, 99.471]|3.8761|0.49662|
|CrI3-B16-long-seed42|all_occupied|I_onsite_s__scalar|165.21|24.607|132.64 [128.34, 136.61]|5.3904|0.23161|
|CrI3-B16-long-seed42|all_occupied|I_onsite_p__scalar+I_onsite_s__scalar|165.21|24.607|62.818 [58.482, 67.274]|2.5528|0.72823|
|CrI3-B16-long-seed42|valence|I_onsite_p__scalar|93.007|5.3822|23.251 [21.638, 25.092]|4.3201|0.79607|
|CrI3-B16-long-seed42|valence|I_onsite_s__scalar|93.007|5.3822|91.385 [89.555, 93.117]|16.979|0.018513|
|CrI3-B16-long-seed42|valence|I_onsite_p__scalar+I_onsite_s__scalar|93.007|5.3822|21.629 [20.017, 23.483]|4.0186|0.81459|

替换分别验证第一类、第二类及二者联合，选择依据为两种窗口 |ΔJ1| 的合计，选择过程未使用替换后的结果。全部 J1/J2/J3/K 及区间见 replacement-fits.csv。

## 拟合与不确定性

每类能量贡献沿用原特征矩阵，拟合 E=E0(几何)−Σ_s J_sΣ_对 e_i·e_j−KΣ_i e_iz²；每对含周期像只算一次，三个壳层可分开。按几何减均值等价于拟合独立 E0。置信区间以整套几何有放回重抽样 1000 次，使用同一批抽样配对计算各类、真实误差和替换结果，取 2.5%/97.5% 分位数。RMSE=残差平方平均的平方根（meV/32原子胞）；R²=1−残差平方和/扣除几何均值后能量平方和。全部系数、RMSE 和几何内 R² 见 bin-fits.csv。J/K 是指定带能量的有效拟合系数，不等同于 DFT 总能量映射。

## 资源、保护与跳过记录

仅 CPU Slurm，不申请 GPU，不训练；排除 qdd10nb24a01g1。每阶段先跑 8 核、32G、4 小时试点，再按实测峰值×1.5申请；任务数组没有并发上限。推理与本征值工作使用节点本地 scratch 和原预约机制，空间不足等待。原始 H 用完删除，本实验不保留新原始 H，仅只读核对旧审计样本。

共记录 0 条单结构跳过，见 control/skipped-structures.json；统计表明确实际结构数。

脚本修复记录见 control/implementation-notes.md。开始/结束 SHA256 核验用于所有读取的旧实验文件、checkpoint、图和 split，结果见 completion.json；未更新 HANDOFF。