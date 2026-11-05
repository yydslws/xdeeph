# xDeepH 当前工作

## 2026-10-17 当前状态

J 三定义结论汇总（含95%区间、四参考结构离散度及总能量缺失局限）：[exchange-j-conclusion-20261017/conclusion.md](results/summaries/exchange-j-conclusion-20261017/conclusion.md)。

当前主线：外部 onsite 标量平移残差校正，见 `experiments/onsite-shift-correction-20261017-v1/`。已有 `report.md` 记录 full 校正仅 1/10 模型通过预设标准；NiBr2 G96-long 的 validation J/DFT 从 0.734818 改善至 0.928205，尚不能宣称全模型有效。后续判断继续按结构隔离及 held-out J / oracle 口径。

本次核对（2026-10-17T17:23:03+08:00）无RUNNING/PENDING作业；最新作业快照及核对时间见 `control/status-20261017/report.md` 和 `control/jobs/current.md`；`sacct` 数据库不可连接，历史作业未据队列消失推定完成。

加权训练与独立两倍长训练均有完成产物，加权实验 `results.md` 已补齐独立两倍长结果，来源对照见 `control/status-20261017/weighted-double-long-status.md`。DTR收口见 `results/summaries/dtr-conclusion-20261017/conclusion.md`：DTR作为次要质量指标，不作为物理精度的替代。

### 2026-10-27 训练策略第一轮实验索引

- `module-swap-dtr-20261105-v1`：按用户要求仅运行技术试跑31675，后续完整端点与模块评估作业31677/31679已取消，实验未判定、不自动续跑。来源：`experiments/module-swap-dtr-20261105-v1/report.md`。

- `synthetic-shift-task-vector-20261104-v1`：第1关负面，第2关未执行。来源：`experiments/synthetic-shift-task-vector-20261104-v1/report.md`。

- `weight-interpolation-radius-20261104-v1`：采样线性半径r*=0.0404217843；后续任务向量相对范数须小于r*才可能支持权重加减。来源：`experiments/weight-interpolation-radius-20261104-v1/report.md`。

- `weight-interpolation-20261104-v1`：路径A存在明显能垒 B=29.0598；路径B存在明显能垒 B=5916.76。来源：`experiments/weight-interpolation-20261104-v1/report.md`。

- `onsite-shift-train-vs-val-20261027-v1`：NiBr2-G96-long 拟合或表达能力问题；NiBr2-G96-long-seed43 拟合或表达能力问题；NiBr2-G96-long-seed44 拟合或表达能力问题；NiBr2-G160-long 拟合或表达能力问题；NiBr2-B16-long 拟合或表达能力问题；NiBr2-B20-long 拟合或表达能力问题；CrI3-G160-long-seed42 混合。来源：`experiments/onsite-shift-train-vs-val-20261027-v1/report.md`。
- `swa-checkpoint-average-20261027-v1`：构建通过：3个params平均方案及共同单点epoch1246已提交评估30543–30557，汇总30559；states仅优化器状态，无归一化统计量，尚无有效性判读。来源：`experiments/swa-checkpoint-average-20261027-v1/report.md`。
- `onsite-spin-vector-weighted-20261027-v1`：pilot逐位还原门槛失败，w=64、f=0.0229537、complex64最大误差3.43323e-05 eV，未训练/未扩展CrI3。来源：`experiments/onsite-spin-vector-weighted-20261027-v1/report.md`。

- `onsite-shift-graph-fourier-20261031-v1`：NiBr2训练/验证12项为7项均匀打折、5项混合，G96-long42训练只修q=0使J/DFT 0.724309→0.968387（补回88.53%缺口）；CrI3两split均局域主导，两材料均不支持等幅共同能级移动；NiBr2验证模型Br p及验证/Cr训练逐壳层J因留存数据缺失未完成。来源：`experiments/onsite-shift-graph-fourier-20261031-v1/report.md`。

### 10-10 至 10-16 实验索引（每项一句话）

- `accuracy-vs-paper-20261016-v1`：结论：在本次完整测试集上，差距主要体现为当前模型预测误差更低，已检验的复数处理、补零和平均权重差异不能解释 4.62–18.78 倍差距；但已读取的论文正文和补充材料未给出足够精确的 MAE 定义与逐样本 split，尚不能证明在完全相同的论文评测协议下也提升同样倍数。 来源：`experiments/accuracy-vs-paper-20261016-v1/report.md`。
- `basis-seeds-followup-20261010-v1`：seed后续实验的计划目录；完成结果分别见seed一致性、wide和ensemble实验，不单凭计划认定全部完成。 来源：`experiments/basis-seeds-followup-20261010-v1/PLAN.md`。
- `batch-dependence-20261010`：batch组成会改变预测，已确认共享归一化依赖；非训练更新导致。 来源：`experiments/batch-dependence-20261010/results.md`。
- `bs1-test-remeasure-20261010`：三个可测bs4模型改bs1推理后test MAE恶化85.318–193.942倍，13个配置不兼容模型跳过。 来源：`experiments/bs1-test-remeasure-20261010/results.md`。
- `bs4-model-fix-check-20261016-v1`：三个模型均有修正方案使误差距训练分组口径小于5%，可单结构使用。 来源：`experiments/bs4-model-fix-check-20261016-v1/report.md`。
- `cri3-bilayer-data-train-20261016-v1`：清华云盘链接失效，未取得双层数据，未下载整包或启动训练。 来源：`experiments/cri3-bilayer-data-train-20261016-v1/report.md`。
- `cri3-exchange-j-20261016-v1`：全部占据带J1/DFT约4.832–6.735；K随模型差异很大，应按能带/结构口径分别报告。 来源：`experiments/cri3-exchange-j-20261016-v1/report.md`。
- `cri3-j-error-decomposition-20261016-v1`：J1高估主要来自I onsite p/s标量；G160-long主要为I p与Cr d。 来源：`experiments/cri3-j-error-decomposition-20261016-v1/report.md`。
- `cri3-nanotube-bands-paper-20261016-v1`：四模型、两磁结构的Γ–Z能带及论文DFT数字对照已完成，逐模型误差见主表。 来源：`experiments/cri3-nanotube-bands-paper-20261016-v1/report.md`。
- `cri3-wide-degrees-20261012-v1`：5–20 度下，long 的 DTR 是 short 的 1.65–2.59 倍。 来源：`experiments/cri3-wide-degrees-20261012-v1/results.md`。
- `deps-cuda12-stable-20261011-v1`：新环境里 bs 依赖仍在，最大相对差异 0.0615567；这次换版本没有消除问题。 来源：`experiments/deps-cuda12-stable-20261011-v1/results.md`。
- `dft-rotation-check-20261014-v1`：原始OpenMX输入未找到，0度H复现条件未能核验；已完成图结构/磁矩方向一致性检查，未运行DFT。 来源：`experiments/dft-rotation-check-20261014-v1/report.md`。
- `dft-soc-check-20261016-v1`：结论：CrI3 开了自旋轨道耦合；NiBr2 开了自旋轨道耦合。 来源：`experiments/dft-soc-check-20261016-v1/report.md`。
- `dtr-locality-20261010-v1`：CrI3 审计结构的六配对合并新增 hopping R² 有 94.0% 在跳数 ≥1，但实空间最大份额仅是壳层 1 的 29.9%；NiBr2 审计结构的六配对合并新增 hopping R² 有 91.1% 在跳数 ≥1，但实空间最大份额仅是壳层 4 的 26.7%。 来源：`experiments/dtr-locality-20261010-v1/results.md`。
- `dtr-physics-20261011-v1`：目前没有证据证明 stage 内 DTR 明显反映 J13 物理误差，也不能按预设标准直接宣布毛刺无害：DTR 的分层相关很弱，但 MAE 对物理误差并没有稳定为正。 来源：`experiments/dtr-physics-20261011-v1/results.md`。
- `dtr-seed-consistency-20261010-v1`：CrI3 的 long 毛刺方向比 short 更依赖 seed，新增部分多数相关很弱，但三对仍有共享信号；NiBr2 G96 的新增部分共享更强，不能说全是随机长出来的。 来源：`experiments/dtr-seed-consistency-20261010-v1/results.md`。
- `j-error-decomposition-20261011-v1`：DFT 的 J 在固定价带下拟合很稳：J13=-0.094167，95%区间 [-0.095319, -0.093113]，半宽约±1.17%；但换价带最大变33.75%，没通过先定的“所有设置±10%”标准。 来源：`experiments/j-error-decomposition-20261011-v1/results.md`。
- `j-error-decomposition-20261012-v2`：修正后，七个模型的一阶近似都通过了 0.8–1.2 的闭合门槛。 来源：`experiments/j-error-decomposition-20261012-v2/results.md`。
- `magnetic-coverage-20261010-v1`：两材料训练磁矩覆盖288/288球面格；覆盖不足不能统一解释long DTR增加。 来源：`experiments/magnetic-coverage-20261010-v1/results.md`。
- `ni3d-onsite-shift-20261012-v1`：Ni d逐结构/原子平移是J偏小主因，G96-long42替DFT平移使比值0.724→0.968，联合Br p约0.983–0.990。 来源：`experiments/ni3d-onsite-shift-20261012-v1/results.md`。
- `nibr2-depth5-short-20261013-v1`：五层短训练没有通过预设J门槛。 来源：`experiments/nibr2-depth5-short-20261013-v1/results.md`。
- `nibr2-double-long-20261011-v1`：加长训练后，J13 仍停在原 long 的水平附近，末段也基本不涨了。 来源：`experiments/nibr2-double-long-20261011-v1/results.md`。
- `nibr2-spiral-bands-paper-20261016-v1`：论文DFT带隙1.291052 eV；B20-short中点对齐MAE=1.781881 meV，单结构short优于long。 来源：`experiments/nibr2-spiral-bands-paper-20261016-v1/report.md`。
- `nibr2-spiral-energy-20261016-v1`：long螺旋态比铁磁低约370–430 meV/Ni；3×3数据J1/J3混叠，属于不可信外推。 来源：`experiments/nibr2-spiral-energy-20261016-v1/report.md`。
- `onsite-magnetic-dependence-20261013-v1`：近邻磁不变量仅解释约−7.5%至7.6%的总一阶J误差，简单描述量不足以解释大部分误差。 来源：`experiments/onsite-magnetic-dependence-20261013-v1/results.md`。
- `onsite-weighted-retrain-20261013-v1`：加权best J=0.7738 [0.7462,0.8046]、全矩阵MAE为原long 0.982倍，未过门槛，独立未加权两倍长已完成1322 epoch、末周期J=0.633887，已补入results.md。 来源：`experiments/onsite-weighted-retrain-20261013-v1/results.md`。
- `seed-ensemble-20261011-v1`：CrI3 long平均后DTR保留0.77–0.88，存在共享残差或幅度不均；NiBr2 long平均H的J=0.6511、seed均值0.6496，未明显受损。 来源：`experiments/seed-ensemble-20261011-v1/results.md`。
- `smoothness-derivative-ranking-20261014-v1`：52模型求导后基函数间/seed内离散比最高0.72，低于2门槛，各组不能可靠排名。 来源：`experiments/smoothness-derivative-ranking-20261014-v1/figure-notes.md`。
- `smoothness-figure-20261013-v1`：原子自身onsite高阶远小于验证误差；单路径观察不替代物理精度。 来源：`experiments/smoothness-figure-20261013-v1/figure-notes.md`。
- `smoothness-hopping-bands-20261014-v1`：第9阶以上hopping/验证误差最高5.522%；NiBr2能量第3阶以上占低阶0.50%–6.07%，不能直接沿用onsite极光滑结论。 来源：`experiments/smoothness-hopping-bands-20261014-v1/figure-notes.md`。
- `smoothness-robustness-20261014-v1`：五位置onsite高阶≤0.601%验证误差，hopping最高5.522%；约5%是量级而非严格上界。 来源：`experiments/smoothness-robustness-20261014-v1/figure-notes.md`。
- `supercell-residual-source-20261015-v1`：主要超胞残差来自原有 TRLayerNorm 的填充边贡献；不是另外发现了一个新的归一化模块。 来源：`experiments/supercell-residual-source-20261015-v1/report.md`。
- `supercell-size-test-20261015-v1`：1. 不校正时，NiBr2 超胞 H MAE（按模型和胞平均四结构）为 1298.6–4917.3 μeV，DFT 带隙中点 ±3 eV 内本征值 MAE 为 22.056–127.71 meV。 来源：`experiments/supercell-size-test-20261015-v1/report.md`。
- `zenodo-xdeeph-dataset-check-20261015-v1`：CrI3公开包没有S且980结构含100套坐标，不能共用一个S；两包ID与本地图一致，抽样H吻合。 来源：`experiments/zenodo-xdeeph-dataset-check-20261015-v1/report.md`。

## 历史：2026-10-06（原文保留）

# xDeepH 当前工作

## 当前实验定义

Basis Size Comparison：CrI3 / NiBr2；Gaussian 96 / 128 / 160；Bessel 12 / 16 / 20；
每个配置有 short（44,000）和 long（202,000）budget，共 24 个目标位置。

Gaussian 默认配置 `basis_num=0` 在科学汇报中写为 `absolute_basis_num=128`。
Gaussian 和 Bessel 数量尺度不同，不按相同数字推断等容量。
配对实验固定 material、dataset/split、backbone、optimizer、batch、blocks 和 seed；
预算改变对应已有 short/long 运行，不等同于所有配对都从同一个 checkpoint 续训。

当前研究 Hamiltonian validation MAE 与 fixed-|m| magnetic direction response。

## 完成状态与规则

2026-10-06：**24/24 complete**。24 个当前正式 per-run `results.csv` 均有
validation MAE、DTR、`status=done`、`metric_version=se-taylor-v1`。
训练日志证实完成，配置对应正确 material/basis/budget，MAE 与 best validation
记录一致；DTR 的 8 个方向 residual 数量及算术均值已校验。

正式 Directional Taylor Residual 为 4 个 validation structures × 2 个 tangent
directions 的 8 个 residual 算术平均。主线只使用 fixed-|m| 方向响应。

全部配置都测 DTR，不按 MAE 筛选，不设置 MAE gate。
Pareto 严格按 material × stage × budget 在当前全部 6 个已完成候选内计算；
两个 objective 为 validation MAE 和 DTR mean，均越低越好。
历史 sweep 不进入当前 24 点排名。

| 组 | Best MAE | 参与比较配置数 | Pareto |
|---|---:|---:|---|
| CrI3 short | 8.049959e-5 | 6 | G96、G160 |
| CrI3 long | 4.743669e-5 | 6 | G160、B12 |
| NiBr2 short | 5.942060e-5 | 6 | G96、G128 |
| NiBr2 long | 2.967590e-5 | 6 | B20 |

G = Gaussian，B = Bessel。NiBr2 short 三个 Bessel 候选均已测 DTR 并参与 Pareto，
均被 G128 同时在 MAE 和 DTR 上支配。正式 G128 使用已完成的
`retrain-20261002-basis-gaussian-default128` short/long 配对。

训练已稳定使用 patched `deeph-xlafix` + per-run isolated JAX cache。

## 最新主要科学观察

- 没有普遍单调 basis-size law。CrI3 曲线多数非单调；NiBr2 Bessel MAE 在两个
  budget 下都随 basis 增大而下降，但该局部趋势不能推广到所有 family/material。
- long 对 12/12 配对的 MAE 均有改善：CrI3 39.776%–42.582%，NiBr2
  47.749%–60.466%。DTR 有 7 个改善、5 个变差；MAE 与 DTR 响应可以解耦。
- 同时改善 MAE 和 DTR：CrI3 G96/B12/B16，NiBr2 G96/B12/B16/B20。
- MAE 改善但 DTR 变差：CrI3 G128/G160/B20，NiBr2 G128/G160。
- capacity × budget 有明显描述性 interaction：两个材料 Gaussian 最佳 MAE
  basis 从 short G96 变为 long G160；NiBr2 Gaussian 最佳 DTR 从 G128 变为
  G96；Pareto frontier 随 material/budget 改变。
- NiBr2 long B20 同时拥有组内最低 MAE 和 DTR，支配另外 5 个候选；
  accuracy-smoothness tradeoff 并非每组都必然存在。
- 单次配置和 4 个采样结构尚不能支撑统计显著性或普适性结论；
  材料间扰动尺度不同，不合并比较 DTR 绝对数值。

## 下一步科研问题

研究 DTR 与 MAE 解耦的机制、budget 如何改变 family 内的容量排序，以及当前
结构采样与单 seed 下结论的不确定性。当前 24 点已完成收口，无等待训练/DTR 项；
后续科研问题不构成本次任务的新训练或新测评安排。

实验结论：`experiments/basis-size-comparison-20260929/results.md`。
正式汇总与图：`results/summaries/basis-size-comparison/`。
