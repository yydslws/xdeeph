# 实验索引

更新：2026-11-05。覆盖 experiments/ 的全部一级实验目录（包括原有链接别名），每个目录仅一行；子目录是各实验的阶段记录，不重复计为独立实验。

状态仅用：**现行 / 已结论 / 被取代 / 中止**。现行表示当前引用入口或尚未确认结案的记录，后者明确标“待确认”，不表示有运行作业；已结论包含负面及范围受限的完成结果；被取代注明取代范围；中止不等于科学负面。未获证实的日期、结论和取代关系均不推测。日期优先目录中声明的实验日期，无日期则引用文档日期或待确认。

本轮权重空间探索按判据关闭，完成的负面实验归“已结论”，不误标“中止”；没有复写原实验判据。光滑性主指标见[360点傅里叶方法](../methods/fourier_smoothness/CURRENT.md)，DTR仅为[次要指标](../results/summaries/dtr-conclusion-20261017/conclusion.md)。

## 基组与网络对比

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|2026-10-10|[basis-seeds-followup-20261010-v1](basis-seeds-followup-20261010-v1/)|待确认：seed后续实验的计划目录；完成结果分别见seed一致性、wide和ensemble实验，不单凭计划认定全部完成（[来源](basis-seeds-followup-20261010-v1/PLAN.md)）|现行|待确认|
|2026-09-29|[basis-size-comparison-20260929](basis-size-comparison-20260929/)|24/24完成，无普遍单调基组规律；long的12/12配对MAE改善，DTR为7改善、5变差（[来源](basis-size-comparison-20260929/results.md)）|已结论|—（未见明确取代记录）|
|2026-09-29|[capacity-scan-20260929](capacity-scan-20260929/)|basis-size-comparison-20260929的目录链接别名，非独立实验（[来源](capacity-scan-20260929/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-01（文档日期）|[cri3-backbone-sweep](cri3-backbone-sweep/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；取代关系待确认（[来源](cri3-backbone-sweep/results.md)）|已结论|待确认|
|2026-10-01（文档日期）|[cri3-basis-sweep-short](cri3-basis-sweep-short/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；当前基组比较入口已转为24点对比（原成员与结果保留）（[来源](cri3-basis-sweep-short/results.md)）|被取代|[basis-size-comparison-20260929](basis-size-comparison-20260929/)|
|2026-10-01（文档日期）|[cri3-long-comparison](cri3-long-comparison/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；取代关系待确认（[来源](cri3-long-comparison/results.md)）|已结论|待确认|
|2026-10-01（文档日期）|[nibr2-backbone-sweep](nibr2-backbone-sweep/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；取代关系待确认（[来源](nibr2-backbone-sweep/results.md)）|已结论|待确认|
|2026-10-01（文档日期）|[nibr2-basis-sweep-short](nibr2-basis-sweep-short/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；当前基组比较入口已转为24点对比（原成员与结果保留）（[来源](nibr2-basis-sweep-short/results.md)）|被取代|[basis-size-comparison-20260929](basis-size-comparison-20260929/)|
|2026-10-01（文档日期）|[nibr2-long-comparison](nibr2-long-comparison/)|2026-10-01历史证据快照，保留原成员和缺失项，不进入24点基组比较；取代关系待确认（[来源](nibr2-long-comparison/results.md)）|已结论|待确认|

## 光滑性与DTR

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|待确认|[a0-noise-baseline](a0-noise-baseline/)|CrI3 96/96、NiBr2 44/96方向点与当时噪声基线相容，不单独确认真实信号或来源（[来源](a0-noise-baseline/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-08（文档日期）|[a1-noise-source](a1-noise-source/)|N2在5/5模型消除可检出重复差异；N6批处理平均预测最大偏移4.22%（[来源](a1-noise-source/results.md)）|已结论|—（未见明确取代记录）|
|待确认|[a2-step-scaling](a2-step-scaling/)|待确认：仅有步长缩放输入准备记录，未取得可确认的科学结论（[来源](a2-step-scaling/README.md)）|现行|待确认|
|2026-10-12|[cri3-wide-degrees-20261012-v1](cri3-wide-degrees-20261012-v1/)|5–20 度下，long 的 DTR 是 short 的 1.65–2.59 倍（[来源](cri3-wide-degrees-20261012-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-10|[dtr-locality-20261010-v1](dtr-locality-20261010-v1/)|CrI3 审计结构的六配对合并新增 hopping R² 有 94.0% 在跳数 ≥1，但实空间最大份额仅是壳层 1 的 29.9%；NiBr2 审计结构的六配对合并新增 hopping R² 有 91.1% 在跳数 ≥1，但实空间最大份额仅是壳层 4 的 26.7%（[来源](dtr-locality-20261010-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-11|[dtr-physics-20261011-v1](dtr-physics-20261011-v1/)|目前没有证据证明 stage 内 DTR 明显反映 J13 物理误差，也不能按预设标准直接宣布毛刺无害：DTR 的分层相关很弱，但 MAE 对物理误差并没有稳定为正（[来源](dtr-physics-20261011-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-10|[dtr-seed-consistency-20261010-v1](dtr-seed-consistency-20261010-v1/)|CrI3 的 long 毛刺方向比 short 更依赖 seed，新增部分多数相关很弱，但三对仍有共享信号；NiBr2 G96 的新增部分共享更强，不能说全是随机长出来的（[来源](dtr-seed-consistency-20261010-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-09|[fp64-mechanism-20261009](fp64-mechanism-20261009/)|DTR分区重算及残差平方可加性通过；near-target与hopping重叠，不能相加（[来源](fp64-mechanism-20261009/results.md)）|已结论|—（未见明确取代记录）|
|待确认|[fp64-noise-validation](fp64-noise-validation/)|40/40 fp64方向点超出本批重复噪声基线；hopping高阶平台仍在，batch2使MAE增至82–139倍（[来源](fp64-noise-validation/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-10|[magnetic-coverage-20261010-v1](magnetic-coverage-20261010-v1/)|两材料训练磁矩覆盖288/288球面格；覆盖不足不能统一解释long DTR增加（[来源](magnetic-coverage-20261010-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-11|[seed-ensemble-20261011-v1](seed-ensemble-20261011-v1/)|14组合及280个wide结构完成；CrI3残差仍含共享信号或幅度不均，NiBr2平均H的J未明显受损（[来源](seed-ensemble-20261011-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-14|[smoothness-derivative-ranking-20261014-v1](smoothness-derivative-ranking-20261014-v1/)|52模型求导后基函数间/seed内离散比最高0.72，低于2门槛，各组不能可靠排名（[来源](smoothness-derivative-ranking-20261014-v1/figure-notes.md)）|已结论|—（未见明确取代记录）|
|2026-10-13|[smoothness-figure-20261013-v1](smoothness-figure-20261013-v1/)|原子自身onsite高阶远小于验证误差；单路径观察不替代物理精度（[来源](smoothness-figure-20261013-v1/figure-notes.md)）|已结论|—（未见明确取代记录）|
|2026-10-14|[smoothness-hopping-bands-20261014-v1](smoothness-hopping-bands-20261014-v1/)|第9阶以上hopping/验证误差最高5.522%；NiBr2能量第3阶以上占低阶0.50%–6.07%，不能直接沿用onsite极光滑结论（[来源](smoothness-hopping-bands-20261014-v1/figure-notes.md)）|现行|—|
|2026-10-14|[smoothness-robustness-20261014-v1](smoothness-robustness-20261014-v1/)|五位置onsite高阶≤0.601%验证误差，hopping最高5.522%；约5%是量级而非严格上界（[来源](smoothness-robustness-20261014-v1/figure-notes.md)）|现行|—|
|2026-10-08（文档日期）|[spectral-smoothness](spectral-smoothness/)|独立spec-rough-v1为72点噪声校准谱协议，S5仅验证子集；当前360点高阶指标另见统一方法（[来源](spectral-smoothness/README.md)）|被取代|[360点方法](../methods/fourier_smoothness/CURRENT.md)|

## 交换 J、在位平移与磁响应

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|2026-10-18|[common-reference-identifiability-20261018-v1](common-reference-identifiability-20261018-v1/)|独立参考未给出一致共同误差份额，不能确认约40%来自共同参考偏差（[来源](common-reference-identifiability-20261018-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[cri3-exchange-j-20261016-v1](cri3-exchange-j-20261016-v1/)|全部占据带J1/DFT约4.832–6.735；K随模型差异很大，应按能带/结构口径分别报告（[来源](cri3-exchange-j-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[cri3-j-error-decomposition-20261016-v1](cri3-j-error-decomposition-20261016-v1/)|J1高估主要来自I onsite p/s标量；G160-long主要为I p与Cr d（[来源](cri3-j-error-decomposition-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-19|[cri3-torque-diagnosis-20261019-v1](cri3-torque-diagnosis-20261019-v1/)|CrI3 G160-long两参考结构的磁性onsite自旋块去除份额97.64%，不推广全模型（[来源](cri3-torque-diagnosis-20261019-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-18|[fm-reference-exchange-20261018-v1](fm-reference-exchange-20261018-v1/)|近共线逐壳一致性通过，但全部8组严格FM转矩门槛失败，不能据此判FM物理基态（[来源](fm-reference-exchange-20261018-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-18|[frozen-vs-full-response-20261018-v1](frozen-vs-full-response-20261018-v1/)|待确认：原报告称正式计算未全部完成，尚无全模型完整响应结论（[来源](frozen-vs-full-response-20261018-v1/report.md)）|现行|待确认|
|2026-10-11|[j-error-decomposition-20261011-v1](j-error-decomposition-20261011-v1/)|旧敏感度1–288带与精确J的109–288价带不一致，旧一阶归因不能作精确解释（[来源](j-error-decomposition-20261011-v1/results.md)）|被取代|[j-error-decomposition-20261012-v2](j-error-decomposition-20261012-v2/)|
|2026-10-12|[j-error-decomposition-20261012-v2](j-error-decomposition-20261012-v2/)|修正后，七个模型的一阶近似都通过了 0.8–1.2 的闭合门槛（[来源](j-error-decomposition-20261012-v2/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-17|[j1-j3-separation-feasibility-20261017-v1](j1-j3-separation-feasibility-20261017-v1/)|4×4胞几何上可解除J1/J3混叠，但原始输入与DFT复现条件不足，不能开始可信新DFT（[来源](j1-j3-separation-feasibility-20261017-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-17|[lkag-exchange-20261017-v1](lkag-exchange-20261017-v1/)|冻结非共线场下NiBr2 J13/DFT=0.991–0.995、CrI3 J1/DFT=1.006–1.013；定义不等同总能量交换（[来源](lkag-exchange-20261017-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-18|[mae-j-reference-audit-20261018-v1](mae-j-reference-audit-20261018-v1/)|旧带能量J的onsite归因有数值证据，但共同参考方向不可忽略，不能提升为真实交换机制（[来源](mae-j-reference-audit-20261018-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-12|[ni3d-onsite-shift-20261012-v1](ni3d-onsite-shift-20261012-v1/)|Ni d逐结构/原子平移是原价带和J偏小主因（oracle归因），G96-long42替DFT平移使比值0.724→0.968，联合Br p约0.983–0.990（[来源](ni3d-onsite-shift-20261012-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[nibr2-spiral-energy-20261016-v1](nibr2-spiral-energy-20261016-v1/)|long螺旋态比铁磁低约370–430 meV/Ni；3×3数据J1/J3混叠，属于不可信外推（[来源](nibr2-spiral-energy-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-13|[onsite-magnetic-dependence-20261013-v1](onsite-magnetic-dependence-20261013-v1/)|近邻磁不变量仅解释约−7.5%至7.6%的总一阶J误差，简单描述量不足以解释大部分误差（[来源](onsite-magnetic-dependence-20261013-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-17|[onsite-shift-correction-20261017-v1](onsite-shift-correction-20261017-v1/)|可部署full校正仅1/10模型通过预设标准，未证明全模型有效（[来源](onsite-shift-correction-20261017-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-17|[onsite-shift-diagnosis-20261017-v2](onsite-shift-diagnosis-20261017-v2/)|3/4 CrI3模型满足几何内oracle/CV诊断；SOC方向特征未过预设门槛（[来源](onsite-shift-diagnosis-20261017-v2/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-31|[onsite-shift-graph-fourier-20261031-v1](onsite-shift-graph-fourier-20261031-v1/)|NiBr2训练/验证7项均匀打折、5项混合；G96-long42训练仅修q=0补回88.53% J缺口，部分配体/逐壳J未完成（[来源](onsite-shift-graph-fourier-20261031-v1/report.md)）|现行|—|
|2026-10-27|[onsite-shift-train-vs-val-20261027-v1](onsite-shift-train-vs-val-20261027-v1/)|NiBr2六个long模型均为拟合或表达能力问题，CrI3 G160-long为混合（[来源](onsite-shift-train-vs-val-20261027-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-18|[tangential-response-matrix-20261018-v1](tangential-response-matrix-20261018-v1/)|未按显著性门槛确证“标量J掩盖其他误差”，逐模型完整K与转矩误差保留（[来源](tangential-response-matrix-20261018-v1/report.md)）|已结论|—（未见明确取代记录）|

## 训练策略

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|2026-10-01|[cri3-short-retrain-20261001](cri3-short-retrain-20261001/)|待确认：报告记录7个重训在迁移时取消且无科学结果，后续恢复完成情况未确认（[来源](cri3-short-retrain-20261001/results.md)）|现行|待确认|
|2026-10-13|[nibr2-depth5-short-20261013-v1](nibr2-depth5-short-20261013-v1/)|五层短训练没有通过预设J门槛（[来源](nibr2-depth5-short-20261013-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-11|[nibr2-double-long-20261011-v1](nibr2-double-long-20261011-v1/)|加长训练后，J13 仍停在原 long 的水平附近，末段也基本不涨了（[来源](nibr2-double-long-20261011-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-27|[onsite-spin-vector-weighted-20261027-v1](onsite-spin-vector-weighted-20261027-v1/)|pilot逐位还原门槛失败，w=64、f=0.0229537、complex64最大误差3.43323e-05 eV，未训练/未扩展CrI3（[来源](onsite-spin-vector-weighted-20261027-v1/report.md)）|中止|无（中止）|
|2026-10-13|[onsite-weighted-retrain-20261013-v1](onsite-weighted-retrain-20261013-v1/)|加权best J=0.7738 [0.7462,0.8046]、全矩阵MAE为原long 0.982倍，未过门槛，独立未加权两倍长已完成1322 epoch、末周期J=0.633887，已补入results.md（[来源](onsite-weighted-retrain-20261013-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-27|[swa-checkpoint-average-20261027-v1](swa-checkpoint-average-20261027-v1/)|待确认：报告仅确认SWA构建重读通过及已提交物理评估，尚无有效性判读（[来源](swa-checkpoint-average-20261027-v1/report.md)）|现行|待确认|

## 权重空间探索

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|2026-11-04|[finetune-drift-calibration-20261104-v1](finetune-drift-calibration-20261104-v1/)|12个实测微调组合漂移均低于4.04%，仅支持漂移标定，不证明任务向量可加减；本轮按判据关闭（[来源](finetune-drift-calibration-20261104-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-11-05|[module-swap-dtr-20261105-v1](module-swap-dtr-20261105-v1/)|用户缩减为技术试跑，后续完整端点与7组评估取消，无正负结论，不自动续跑（[来源](module-swap-dtr-20261105-v1/report.md)）|中止|无（中止）|
|2026-11-04|[synthetic-shift-task-vector-20261104-v1](synthetic-shift-task-vector-20261104-v1/)|第1关负面，第2关未执行；按判据关闭（[来源](synthetic-shift-task-vector-20261104-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-11-04|[weight-interpolation-20261104-v1](weight-interpolation-20261104-v1/)|路径A/B能垒B=29.0598/5916.76，均明显；按判据关闭（[来源](weight-interpolation-20261104-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-11-04|[weight-interpolation-radius-20261104-v1](weight-interpolation-radius-20261104-v1/)|采样线性半径r*=0.0404217843，有方向依赖，非权重加减安全保证；按判据关闭（[来源](weight-interpolation-radius-20261104-v1/report.md)）|已结论|—（未见明确取代记录）|

## 数据、环境与数值一致性

|日期|目录名|一句话结论|状态|取代者|
|---|---|---|---|---|
|2026-10-16|[accuracy-vs-paper-20261016-v1](accuracy-vs-paper-20261016-v1/)|结论：在本次完整测试集上，差距主要体现为当前模型预测误差更低，已检验的复数处理、补零和平均权重差异不能解释 4.62–18.78 倍差距；但已读取的论文正文和补充材料未给出足够精确的 MAE 定义与逐样本 split，尚不能证明在完全相同的论文评测协议下也提升同样倍数（[来源](accuracy-vs-paper-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-01|[all-trained-evaluation-20261001](all-trained-evaluation-20261001/)|盘点核实96个保留模型身份；缺失及未完成记录仍保留，不构成新的精度结论（[来源](all-trained-evaluation-20261001/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-10|[batch-dependence-20261010](batch-dependence-20261010/)|batch组成会改变预测，已确认共享归一化依赖；非训练更新导致（[来源](batch-dependence-20261010/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-09|[batch-forward-check-20261009-v1](batch-forward-check-20261009-v1/)|前向预测依赖batch大小与组成，较大误差不是输出ID路由或fp32舍入造成（[来源](batch-forward-check-20261009-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-10|[bs1-test-remeasure-20261010](bs1-test-remeasure-20261010/)|三个可测bs4模型改bs1推理后test MAE恶化85.318–193.942倍，13个配置不兼容模型跳过（[来源](bs1-test-remeasure-20261010/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[bs4-model-fix-check-20261016-v1](bs4-model-fix-check-20261016-v1/)|三个模型均有修正方案使误差距训练分组口径小于5%，可单结构使用（[来源](bs4-model-fix-check-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[cri3-bilayer-data-train-20261016-v1](cri3-bilayer-data-train-20261016-v1/)|数据外链失效，停在第一步，未下载整包、构图或训练（[来源](cri3-bilayer-data-train-20261016-v1/report.md)）|中止|无（中止）|
|2026-10-16|[cri3-nanotube-bands-paper-20261016-v1](cri3-nanotube-bands-paper-20261016-v1/)|四模型、两磁结构的Γ–Z能带及论文DFT数字对照已完成，逐模型误差见主表（[来源](cri3-nanotube-bands-paper-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-19|[cri3-nanotube-gap-diagnosis-20261019-v1](cri3-nanotube-gap-diagnosis-20261019-v1/)|结构敏感性已与论文差距同量级，不能区分模型与结构；未找到论文坐标（[来源](cri3-nanotube-gap-diagnosis-20261019-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-11|[deps-cuda12-stable-20261011-v1](deps-cuda12-stable-20261011-v1/)|新环境里 bs 依赖仍在，最大相对差异 0.0615567；这次换版本没有消除问题（[来源](deps-cuda12-stable-20261011-v1/results.md)）|已结论|—（未见明确取代记录）|
|2026-10-14|[dft-rotation-check-20261014-v1](dft-rotation-check-20261014-v1/)|原始OpenMX输入未找到，0度H复现条件未能核验；已完成图结构/磁矩方向一致性检查，未运行DFT（[来源](dft-rotation-check-20261014-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[dft-soc-check-20261016-v1](dft-soc-check-20261016-v1/)|结论：CrI3 开了自旋轨道耦合；NiBr2 开了自旋轨道耦合（[来源](dft-soc-check-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-19|[moment-clip-code-20261019-v1](moment-clip-code-20261019-v1/)|共用磁矩截断代码及新入口回归通过，旧入口默认行为未改变（[来源](moment-clip-code-20261019-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-18|[moment-range-audit-20261018-v1](moment-range-audit-20261018-v1/)|已记录训练磁矩范围及剔除越界构型敏感性；剔除与截断不等同（[来源](moment-range-audit-20261018-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-16|[nibr2-spiral-bands-paper-20261016-v1](nibr2-spiral-bands-paper-20261016-v1/)|论文DFT带隙1.291052 eV；B20-short中点对齐MAE=1.781881 meV，单结构short优于long（[来源](nibr2-spiral-bands-paper-20261016-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-08（文档日期）|[physical-consistency](physical-consistency/)|待确认：无统一report/results；C0完成内部H(k)核验，CrI3原S重建未完成，旧SOC未知说法须看后续SOC核查（[来源](physical-consistency/c0.md)）|现行|待确认|
|2026-10-17|[supercell-correction-generality-20261017-v1](supercell-correction-generality-20261017-v1/)|10800组合完成；训练均值修正bs1通过、混合batch失败，不具通用性（[来源](supercell-correction-generality-20261017-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-15|[supercell-residual-source-20261015-v1](supercell-residual-source-20261015-v1/)|主要超胞残差来自原有 TRLayerNorm 的填充边贡献；不是另外发现了一个新的归一化模块（[来源](supercell-residual-source-20261015-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-15|[supercell-size-test-20261015-v1](supercell-size-test-20261015-v1/)|不校正时，NiBr2 超胞 H MAE（按模型和胞平均四结构）为 1298.6–4917.3 μeV，DFT 带隙中点 ±3 eV 内本征值 MAE 为 22.056–127.71 meV（[来源](supercell-size-test-20261015-v1/report.md)）|已结论|—（未见明确取代记录）|
|2026-10-01|[v3-gated-evaluation-20261001](v3-gated-evaluation-20261001/)|历史1.20 MAE gate评估，报告仍有未完成项；已完成24点基组比较不使用该gate（[来源](v3-gated-evaluation-20261001/results.md)）|被取代|[basis-size-comparison-20260929](basis-size-comparison-20260929/)|
|2026-10-15|[zenodo-xdeeph-dataset-check-20261015-v1](zenodo-xdeeph-dataset-check-20261015-v1/)|CrI3公开包没有S且980结构含100套坐标，不能共用一个S；两包ID与本地图一致，抽样H吻合（[来源](zenodo-xdeeph-dataset-check-20261015-v1/report.md)）|已结论|—（未见明确取代记录）|
