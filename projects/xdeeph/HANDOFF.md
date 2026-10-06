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

Gate：`MAE <= 1.20 * best comparable MAE`，严格按 material × stage × budget
在当前 6 个候选内重算。仅 gate pass 候选参加 Pareto；两个 objective 为 validation
MAE 和 DTR mean，均越低越好。历史 sweep 不进入当前 24 点排名。

| 组 | Best MAE | Gate threshold | Pareto |
|---|---:|---:|---|
| CrI3 short | 8.049959e-5 | 9.6599508e-5 | G96、G160 |
| CrI3 long | 4.743669e-5 | 5.6924028e-5 | G160、B12 |
| NiBr2 short | 5.942060e-5 | 7.130472e-5 | G96、G128 |
| NiBr2 long | 2.967590e-5 | 3.561108e-5 | B20 |

G = Gaussian，B = Bessel。NiBr2 short 三个 Bessel 候选均 gate failed；
其他候选均 pass。正式 G128 使用已完成的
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
