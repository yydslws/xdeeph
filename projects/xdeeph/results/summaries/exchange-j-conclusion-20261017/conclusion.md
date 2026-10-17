NiBr2 旧价带和口径的 long 模型 J13/DFT 为 0.554–0.724，CrI3 旧全部占据带口径 J1/DFT 为 4.832–6.735；分解与直接替换均支持 onsite 标量平移主导这些带能量误差，而已尝试补救未形成普遍通过门槛的方案。
同批模型的非共线冻结交换场响应却给出 NiBr2 J1+J3/DFT=0.991–0.995、CrI3 J1/DFT=1.006–1.013；它按定义固定 onsite 标量能级，只旋转交换场，因此排除了 onsite 能级随磁构型的自洽变化，但“全部定义差异只来自 onsite 平移”仍是有直接干预证据支持的推断，尚非严格等式。
四参考结构的 DFT NiBr2 J1+J3 相对极差为 2.41%，CrI3 J1 为 36.96%（按 30% 相对极差门槛后者不满足）；现有数据没有 DFT 总能量，三种 J 都尚不能与真实磁性总能量映射裁决。

# Exchange J 结论（2026-10-17，只读汇总）

以上三句的逐项来源、95% 区间和边界条件见下表及各节；区间均直接引用旧结果，本次只对已保存的四结构 J 做均值、标准差和极差汇总，没有推理、重解本征值、训练、DFT 或提交作业。

## 1. 核心表：同批模型，三种定义

单元格为模型/同口径 DFT [95% 区间]。NiBr2 价带列复用 v2 的固定 300 训练结构、109–288 带、Huber、2000 次结构配对 bootstrap；CrI3 两个带和列复用 392 个 validation+test 结构、每几何固定 E0 的 OLS、1000 次几何配对 bootstrap。冻结响应列是每材料 4 个 validation 非共线参考态、2000 次结构配对 bootstrap。**同批模型不等于同一批评估结构或同一能量泛函，列间不能作为受控单变量差分。** NiBr2 只报告 long；CrI3 均 seed42，NiBr2 未写 seed 的为 seed42。

| 模型 | 价带和：Ni J13 / Cr J1 | 全部占据带和 | 冻结交换场：Ni J1+J3 / Cr J1 |
|---|---|---|---|
| NiBr2-G96-long | 0.72411 [0.70271, 0.74797] | NA（现有指定结果未报） | 0.99373 [0.97645, 1.00313] |
| NiBr2-G96-long-seed43 | 0.55432 [0.51898, 0.59170] | NA（现有指定结果未报） | 0.99507 [0.98586, 1.00086] |
| NiBr2-G96-long-seed44 | 0.67044 [0.64724, 0.69502] | NA（现有指定结果未报） | 0.99132 [0.97189, 1.00184] |
| NiBr2-G160-long | 0.68346 [0.65826, 0.70974] | NA（现有指定结果未报） | 0.99312 [0.97631, 1.00239] |
| NiBr2-B16-long | 0.66899 [0.64768, 0.69200] | NA（现有指定结果未报） | 0.99295 [0.97410, 1.00375] |
| NiBr2-B20-long | 0.70400 [0.68945, 0.72057] | NA（现有指定结果未报） | 0.99428 [0.97962, 1.00229] |
| CrI3-G160-short-seed42 | 13.66581 [10.12152, 20.61588] | 5.70499 [4.82328, 6.89058] | 1.00630 [1.00074, 1.01337] |
| CrI3-B16-short-seed42 | 17.08013 [12.56696, 26.27157] | 6.73466 [5.68048, 8.17503] | 1.00622 [1.00194, 1.01201] |
| CrI3-G160-long-seed42 | 11.02238 [8.06254, 16.90973] | 4.83208 [4.15760, 5.73307] | 1.00857 [1.00228, 1.01219] |
| CrI3-B16-long-seed42 | 17.28067 [12.62155, 26.50847] | 6.71370 [5.71571, 8.11796] | 1.01346 [1.00593, 1.01904] |

数值来源：[experiments/j-error-decomposition-20261012-v2/main-window-stability.csv](/share/lws/projects/xdeeph/experiments/j-error-decomposition-20261012-v2/main-window-stability.csv)；[experiments/cri3-exchange-j-20261016-v1/fit.csv](/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/fit.csv)；[experiments/lkag-exchange-20261017-v1/lkag-ratios.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-ratios.csv)；[experiments/lkag-exchange-20261017-v1/control/models.json](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/models.json)。NiBr2 全占据带 NA 是缺少现成拟合/区间，不能用价带窗口扰动或冻结响应替代，本任务不新增计算补值。

### DFT 自身三种定义并列

| DFT / 系数 | 价带和 [95%] | 全部占据带和 [95%] | 冻结交换场响应 [95%] |
|---|---|---|---|
| NiBr2 J13 | -0.09416684 [-0.09531893, -0.09311274]（v2 原生单位/旧磁矩归一） | NA（未报） | -1.72085 [-1.73760, -1.70411] meV（有序对/单位方向） |
| CrI3 J1 | 5.38216 [3.50371, 7.41376] meV | 24.60750 [20.25100, 29.23286] meV | 2.64584 [2.25322, 2.98373] meV（已乘2换为无序键） |

DFT 表来源：[experiments/j-error-decomposition-20261012-v2/DFT-window-reference.csv](/share/lws/projects/xdeeph/experiments/j-error-decomposition-20261012-v2/DFT-window-reference.csv)；[experiments/cri3-exchange-j-20261016-v1/fit.csv](/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/fit.csv)；[experiments/lkag-exchange-20261017-v1/lkag-J.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-J.csv)；[experiments/lkag-exchange-20261017-v1/report.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/report.md)。NiBr2 旧值含磁矩大小归一，不能直接和新 meV/单位方向相减；此处保留原定义并明确标注，不臆造转换。CrI3 新有序对 J1=1.32292 [1.12661,1.49187] meV，乘2后才能与旧无序键比较。

CrI3 DFT 全占据/价带点估计=24.60750/5.38216=4.572 倍；这是 **DFT 两定义系数的比值**，不是模型/DFT 倍率的比，也不是模型两窗口统一相差4.6倍。未保存该跨窗口比值的配对95%区间，本次不把两端CI机械相除充当CI。新无序键 2.64584 meV 相对旧价带与全占据分别低50.84%和89.25%，两者均不满足原预注册30%数值接近门槛；这不证明哪一种等于物理总能量交换。来源同上及 [experiments/lkag-exchange-20261017-v1/control/predeclared.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/predeclared.md)。

### 与 LKAG 报告中旧列的集合差异核对

LKAG 报告旧列引用的是 NiBr2 100、CrI3 196 validation，不是上述300/392结构。为可追溯，现成 validation 比值另列：

| 模型 | 旧价带和 [95%] | 旧全占据带和 [95%] |
|---|---|---|
| NiBr2-G96-long | 0.73482 [0.67025, 0.88569] | NA |
| NiBr2-G96-long-seed43 | 0.53598 [0.43648, 0.62781] | NA |
| NiBr2-G96-long-seed44 | 0.65816 [0.59491, 0.81065] | NA |
| NiBr2-G160-long | 0.71401 [0.63710, 0.86152] | NA |
| NiBr2-B16-long | 0.72375 [0.65798, 0.87293] | NA |
| NiBr2-B20-long | 0.68487 [0.63969, 0.79806] | NA |
| CrI3-G160-short-seed42 | 15.82192 [-70.16471, 101.03243] | 5.98098 [4.21926, 12.18013] |
| CrI3-B16-short-seed42 | 20.07491 [-91.15202, 131.84867] | 7.17975 [4.96162, 15.15243] |
| CrI3-G160-long-seed42 | 13.01926 [-55.40852, 83.67416] | 5.32372 [3.79306, 10.93444] |
| CrI3-B16-long-seed42 | 20.41413 [-92.31876, 133.51832] | 7.50355 [5.24695, 15.72943] |

来源：[experiments/onsite-shift-correction-20261017-v1/corrected-J-ratios.csv](/share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/corrected-J-ratios.csv)；[experiments/onsite-shift-diagnosis-20261017-v2/band-window-J1.csv](/share/lws/projects/xdeeph/experiments/onsite-shift-diagnosis-20261017-v2/band-window-J1.csv)。CrI3 validation DFT 点估计为全占据22.481670、价带4.673239 meV；价带分母在该结构bootstrap中跨零，表中很宽乃至跨负值的比值区间不应解读为稳定倍率。392结构的J1区间则不跨零。

## 2. Onsite 证据链与可说到哪里

**定义上的直接事实：** 冻结交换场方法只在参考磁构型推理一次 H，固定 spin-scalar onsite 能级、交换场幅度、SOC 残差和 hopping，随后只旋转磁性原子 onsite 时间反演奇的纵向交换场。这里“固定 onsite”指固定标量能级及非旋转部分，整个 onsite 自旋矩阵仍随交换场转动。它没有重新自洽，也没有调用模型 H(m) 随磁构型再预测，所以不包含 onsite 标量能级随磁构型的自洽变化；旧能带和拟合用不同磁构型各自的DFT/模型H，包含该变化，也包含 hopping、自旋场等其它构型依赖。来源：[experiments/lkag-exchange-20261017-v1/control/predeclared.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/predeclared.md)、[experiments/lkag-exchange-20261017-v1/report.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/report.md)。

**旧误差来自 onsite 平移有直接干预证据：**

- NiBr2 v2 七模型一阶/精确误差闭合点估计0.9689–1.0004，全部通过0.8–1.2；G96-long为0.9871 [0.9667,1.0074]。其Ni onsite价轨道贡献0.0244318 [0.0222636,0.0262655]，远大于近邻Br–Ni hopping的−0.00002698 [−0.00004753,−0.00000680]（v2原生单位）。来源：[experiments/j-error-decomposition-20261012-v2/results.md](/share/lws/projects/xdeeph/experiments/j-error-decomposition-20261012-v2/results.md)。
- NiBr2 G96-long42 常数校正仍0.724 [0.703,0.746]，逐结构Ni d标量平移oracle到0.968 [0.961,0.975]，换完整Ni d到0.977 [0.972,0.983]，联合Ni d与Br p到0.990 [0.989,0.991]；六个long联合换块为0.983–0.990。这是重解本征值的直接替换证据，支持结构/磁构型相关平移主导，不能简化为全体结构共同常数偏置。来源：[experiments/ni3d-onsite-shift-20261012-v1/results.md](/share/lws/projects/xdeeph/experiments/ni3d-onsite-shift-20261012-v1/results.md)。
- NiBr2 DFT Ni d、Br p能级波动标准差分别0.00529135 [0.00507548,0.00549717]、0.00447235 [0.00434255,0.00458701]；G96-long对DFT波动斜率分别0.693 [0.674,0.712]、0.922 [0.915,0.930]。近邻磁不变量交叉修正仅解释总一阶J误差−7.47%至7.58%，没有推翻平移定位，只说明简单特征未捕捉决定J误差的剩余相关性。来源：[experiments/onsite-magnetic-dependence-20261013-v1/results.md](/share/lws/projects/xdeeph/experiments/onsite-magnetic-dependence-20261013-v1/results.md)（各解释比例CI见 first-order-contributions.csv）。
- CrI3 G160-short全部占据带的I p、I s标量ΔJ1分别49.329 [48.304,50.335]、22.479 [21.991,22.970] meV；G160-long的I p、Cr d分别36.683 [35.308,37.840]、14.861 [14.174,15.488] meV，支持相同onsite机制，具体主导轨道依模型而异。来源：[experiments/cri3-j-error-decomposition-20261016-v1/report.md](/share/lws/projects/xdeeph/experiments/cri3-j-error-decomposition-20261016-v1/report.md)。

CrI3 直接替换前两类后的 J1/DFT [95%] 如下（392结构；不是可部署校正）：

| 模型 | 全部占据带 | 价带 |
|---|---|---|
| CrI3-G160-short-seed42 | 2.78662 [2.21423, 3.46535] | 4.29927 [3.33761, 6.20469] |
| CrI3-B16-short-seed42 | 2.69841 [2.16424, 3.29143] | 4.19918 [3.24156, 6.09010] |
| CrI3-G160-long-seed42 | 2.73751 [2.43753, 3.15894] | 1.46216 [1.30895, 1.76572] |
| CrI3-B16-long-seed42 | 2.55280 [2.22115, 2.97332] | 4.01860 [3.08689, 5.75431] |

来源：[experiments/cri3-j-error-decomposition-20261016-v1/replacement-fits.csv](/share/lws/projects/xdeeph/experiments/cri3-j-error-decomposition-20261016-v1/replacement-fits.csv)；全占据超额J1消除54.7%–72.8%，价带74.0%–95.4%（点估计；未另补造这些比例的CI）。

**跨定义差异的归因属于有证据支持的推断：** “冻结响应排除了磁构型相关 onsite 平移，而带和拟合包含它”是定义事实；“它是新旧结果巨大差异的主要候选来源”与上述分解、逐结构替换一致。但现有实验没有在同一参考态、相同结构集合、窗口和归一化下逐项开关所有自洽响应并闭合新旧J差值；参考态、局域曲率与全局回归、半芯窗口、SOC及其它H(m)项也有变化。因此不能把“来源就是 onsite 平移”写成已严格证明的唯一原因。

冻结响应也仍依赖固定的 onsite 数值，因为它们影响Green函数G；“平移不随转动变化”不等于“响应与平移无关”。其onsite oracle消除NiBr2残余均值误差85.3%–98.3%、CrI3 short为82.0%–85.3%，但CrI3 long仅40.9%–46.0%，未过≥50%的主要解释门槛。原误差仅约1%，比例对小分母敏感；逐模型oracle比值及比例95%区间在 [experiments/lkag-exchange-20261017-v1/lkag-ratios.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-ratios.csv)、[experiments/lkag-exchange-20261017-v1/lkag-oracle.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-oracle.csv)，不能沿用旧结论宣称新定义下所有模型残差也由onsite主导。

## 3. 补救实验：未形成普遍过门槛的方案

| 实验 | 关键结果（J/DFT含现成95%区间） | 判读与来源 |
|---|---|---|
| onsite-weighted-retrain | best 0.773766 [0.746197,0.804575]；全矩阵MAE/原long=0.982391 | 未达J≥0.9且MAE≤1.2倍门槛；[experiments/onsite-weighted-retrain-20261013-v1/results.md](/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/results.md) |
| nibr2-depth5-short | 5层best −0.0709 [−0.1154,−0.0250]；final −0.0681 [−0.1134,−0.0223]；Ni d贡献绝对值较三3层种子均值增加3.8% | 未达预设联合条件；该实验主要判Ni d，不能虚称预注册以J作胜负；[experiments/nibr2-depth5-short-20261013-v1/results.md](/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1/results.md) |
| nibr2-double-long | best epoch1322：0.631357563；末周期epoch1246：0.633887；末三点斜率0.000110993/epoch | 现成checkpoint-metrics.csv不含J的95%区间，记NA，不补算；未达到距1误差再缩小0.05的描述门槛，末段满足变化≤0.02的停滞描述；[experiments/nibr2-double-long-20261011-v1/results.md](/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/results.md)、[experiments/nibr2-double-long-20261011-v1/checkpoint-metrics.csv](/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/checkpoint-metrics.csv) |
| onsite-shift-correction-v1 | full仅1/10通过；Ni G96-long 0.734818 [0.670246,0.885694] → 0.928205 [0.878186,1.094297]；oracle 1.022460 [1.009313,1.048016] | 不能写“所有补救模型均失败”：有个别通过，但没有全模型有效；oracle10/10通过原改善/MAE标准，不表示J全都接近1；[experiments/onsite-shift-correction-20261017-v1/report.md](/share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/report.md) |
| onsite-shift-diagnosis-v2 | Ni G96-long full 0.932241 [0.861441,1.085304]；Cr G160-long full 5.192936 [3.705861,10.651805] | SOC方向特征未过有效门槛；3/4 Cr模型满足几何内oracle≥80%改善且三类CV R²<0.1的联合诊断，B16-short因Cr d R²=0.145例外；[experiments/onsite-shift-diagnosis-20261017-v2/report.md](/share/lws/projects/xdeeph/experiments/onsite-shift-diagnosis-20261017-v2/report.md) |

v1/v2的“通过”遵循各自预设判据，不等于J的95%区间包含1，也不等于物理总能量得到修复。第一轮Ni d full嵌套CV R²最高0.244843，Cr I p/s约0.0065–0.0192，说明目前特征和校正不足。来源：[experiments/lkag-exchange-20261017-v1/closeout.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/closeout.md)及上两份报告。

## 4. 四参考结构离散度：补表

原 report.md 未给四结构逐值与跨结构离散度，故直接读取现有 noncollinear/{pilot,full}/模型/结构/{DFT,model,oracle}/result.json。本次只汇总标量J，未调用旧脚本或计算响应。全部逐结构路径、J1/J2/J3/J13、离散度保存在 [results/summaries/exchange-j-conclusion-20261017/reference-dispersion.csv](/share/lws/projects/xdeeph/results/summaries/exchange-j-conclusion-20261017/reference-dispersion.csv)；重复DFT保留每模型配对值，不混用不同自适应网格。

**30%口径澄清：** [experiments/lkag-exchange-20261017-v1/control/predeclared.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/predeclared.md)中的30%是新旧定义数值接近门槛，未预先定义跨结构离散度公式。本节按用户要求以相对极差 D=(max J−min J)/|均值J| ≤30%作明确检查，同时列样本CV=s(ddof=1)/|均值|和最大偏离 A=max|J−均值|/|均值|。D是本次汇总选定的操作口径，不能追称原预注册统计量；不同公式会改变“通过”判断。离散度为四个固定结构的描述统计，不另冒充95%置信区间；均值95%区间引用原lkag-J.csv。

| 材料/来源/系数 | 四结构J（meV，按下述ID顺序） | 均值 [原95%] meV | CV | 相对极差D | 最大偏离A | D≤30% |
|---|---|---|---|---|---|---|
| NiBr2 DFT J1 | 0.340830, 0.341530, 0.306765, 0.320717 | 0.32746 [0.31374, 0.34118] | 5.14% | 10.62% | 6.32% | 是 |
| NiBr2 DFT J2 | 0.012434, 0.010425, 0.014804, 0.017141 | 0.01370 [0.01143, 0.01597] | 21.23% | 49.02% | 25.11% | **否** |
| NiBr2 DFT J3 | -2.042946, -2.047639, -2.050279, -2.052396 | -2.04831 [-2.05134, -2.04478] | 0.20% | 0.46% | 0.26% | 是 |
| NiBr2 DFT J13 | -1.702116, -1.706109, -1.743514, -1.731679 | -1.72085 [-1.73760, -1.70411] | 1.16% | 2.41% | 1.32% | 是 |
| NiBr2-G96-long J13 | -1.646749, -1.712122, -1.748311, -1.733086 | -1.71007 [-1.74070, -1.66833] | 2.62% | 5.94% | 3.70% | 是 |
| NiBr2-G96-long-seed43 J13 | -1.669443, -1.707778, -1.744815, -1.727465 | -1.71238 [-1.73614, -1.68395] | 1.89% | 4.40% | 2.51% | 是 |
| NiBr2-G96-long-seed44 J13 | -1.637220, -1.710347, -1.745630, -1.730490 | -1.70592 [-1.73806, -1.66054] | 2.82% | 6.35% | 4.03% | 是 |
| NiBr2-G160-long J13 | -1.647470, -1.705843, -1.749124, -1.733615 | -1.70901 [-1.74137, -1.66901] | 2.62% | 5.95% | 3.60% | 是 |
| NiBr2-B16-long J13 | -1.642170, -1.706122, -1.752190, -1.734409 | -1.70872 [-1.74330, -1.66523] | 2.82% | 6.44% | 3.89% | 是 |
| NiBr2-B20-long J13 | -1.654748, -1.711190, -1.745989, -1.732104 | -1.71101 [-1.73905, -1.67409] | 2.35% | 5.33% | 3.29% | 是 |
| CrI3 DFT J1 | 1.347396, 1.540024, 1.353179, 1.051084 | 1.32292 [1.12661, 1.49187] | 15.28% | 36.96% | 20.55% | **否** |
| CrI3 DFT J2 | 0.667675, 0.647238, 0.647468, 0.690348 | 0.66318 [0.64735, 0.67963] | 3.09% | 6.50% | 4.10% | 是 |
| CrI3 DFT J3 | -0.148233, -0.157467, -0.168831, -0.194699 | -0.16731 [-0.18539, -0.15285] | 12.02% | 27.77% | 16.37% | 是 |
| CrI3-G160-short-seed42 J1 | 1.352671, 1.545883, 1.376172, 1.050287 | 1.33125 [1.13176, 1.49758] | 15.48% | 37.23% | 21.11% | **否** |
| CrI3-B16-short-seed42 J1 | 1.348652, 1.547078, 1.373239, 1.055642 | 1.33115 [1.13504, 1.49747] | 15.31% | 36.92% | 20.70% | **否** |
| CrI3-G160-long-seed42 J1 | 1.364743, 1.556061, 1.366901, 1.049308 | 1.33425 [1.12871, 1.50823] | 15.74% | 37.98% | 21.36% | **否** |
| CrI3-B16-long-seed42 J1 | 1.375447, 1.562137, 1.372335, 1.052993 | 1.34073 [1.13361, 1.51469] | 15.76% | 37.98% | 21.46% | **否** |

结构顺序：NiBr2=129、470、243、181；CrI3=16_9、44_3、76_7、57_3。DFT取各材料首模型的配对计算，与旧报告主表一致；其余配对DFT及oracle均见CSV。来源：[experiments/lkag-exchange-20261017-v1/control/selection.json](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/selection.json)、[experiments/lkag-exchange-20261017-v1/lkag-J.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-J.csv)及CSV逐行source绝对路径。

判读：NiBr2主系数J1+J3及所有六模型均通过相对极差30%；CrI3 DFT与四模型J1相对极差约37%–38%，**不通过**。DFT NiBr2较小的J2相对极差49.02%也不通过，不能写成所有壳层稳定。若只看CV，主系数均低于30%；若看最大偏离，CrI3 J1也低于30%，所以必须同时交代统计定义。模型/DFT比值接近1反映配对误差小，不意味着各参考构型的J绝对值几乎不变。

n=4且选择最接近FM的既有非共线结构（Cr四种几何），CI仅反映该小样本。DFT转矩RMS Ni=12.561–18.833、Cr=2.053–4.187 meV，投影残差均值Ni=0.3065–0.4077、Cr=0.2248–0.2433；参考态非驻点且非纯Heisenberg，各向同性投影不能代替完整交换张量。来源：[experiments/lkag-exchange-20261017-v1/report.md](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/report.md)、[experiments/lkag-exchange-20261017-v1/lkag-diagnostics.csv](/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/lkag-diagnostics.csv)。

## 5. 总能量缺失与裁决所需数据

**现有数据没有逐磁构型DFT自洽总能量。** Zenodo两个包是H、磁矩、费米能、几何/轨道等文件，NiBr2另有S，CrI3公开包连S也没有；本地评估使用图中的H/S等数据，没有可用于此裁决的总能量标签。公开包完整文件类别及本地图核对见 [experiments/zenodo-xdeeph-dataset-check-20261015-v1/report.md](/share/lws/projects/xdeeph/experiments/zenodo-xdeeph-dataset-check-20261015-v1/report.md)、[experiments/zenodo-xdeeph-dataset-check-20261015-v1/archive-summary.json](/share/lws/projects/xdeeph/experiments/zenodo-xdeeph-dataset-check-20261015-v1/archive-summary.json)；本地带和而非总能量的定义见 [experiments/dft-rotation-check-20261014-v1/report.md](/share/lws/projects/xdeeph/experiments/dft-rotation-check-20261014-v1/report.md)、[experiments/nibr2-spiral-energy-20261016-v1/report.md](/share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1/report.md)。不能把“包和图只有H、S、磁矩和费米能”理解为CrI3公开包含S，或忽略其几何等元数据。

价带和省略半芯占据贡献；全部占据带和仍不是DFT总能量，缺少Hartree/交换关联双计数修正、离子等总能量项；冻结交换场响应是固定参考势的磁力定理近似，排除了自洽响应。因此三种定义均不能直接对照或被称为“真实磁性总能量J”，新J/DFT接近1只证明模型复现了这次DFT H的冻结响应。

要裁决，需要同一几何、同一基组/赝势、电子数、SOC、k网格、收敛阈值下，一组受控磁方向的非共线 **自洽DFT总能量差**（含原始OpenMX输入/输出、实际磁矩方向与模长、约束场及约束能校正口径）；在共同参考态做独立局部单点/成对小角旋转及正负角步长收敛，可与冻结曲率比较并分离转矩、各向异性和非Heisenberg项。若要独立裁决NiBr2 J1/J3，还需能打破3×3周期混叠的更大胞或独立磁构型/波矢。最好同时保留每构型H、S、密度/自洽势与总能量分项，才能检验onsite变化及双计数项如何抵消或改变带能量差。以上是所需数据清单，本次没有运行或提交这些计算。

## 6. 本次交付与保护

只新增本目录的 conclusion.md、reference-dispersion.csv 和 sources-sha256.csv，并按要求在 HANDOFF.md 当前状态追加一行；旧实验文件全程只读。sources-sha256.csv记录实际读取来源的SHA256，生成完成时逐一复核一致；不读取checkpoint、不操作作业。
