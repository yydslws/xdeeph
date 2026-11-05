# DTR：次要方向响应质量指标

更新：2026-11-05。当前光滑性主指标为[360点傅里叶分解](../fourier_smoothness/CURRENT.md)。Directional Taylor Residual（DTR）按[2026-10-17结论收口](../../results/summaries/dtr-conclusion-20261017/conclusion.md)降为次要质量指标，不作为物理精度的替代，也不再是统一光滑性主指标。

## 保留的历史定义：se-taylor-v1

固定磁矩模长，仅改变方向；四个验证结构、每结构两个切向方向，各用六个有符号扰动拟合固定中心三次响应：

```text
H(s) − H(0) = A1 s + A2 s² + A3 s³
DTR_direction = ||拟合残差||F / (||响应||F + 1e-12)
DTR = 八个方向 residual 的算术均值
```

矩阵范围为 full-canonical 有效元素。原CrI3使用保留计划中的0.1/0.25/0.5弦长倍率及训练磁矩标准差；原NiBr2为±5/10/20°、固定模长。径向响应仅作诊断。旧输入、步长和历史结果保留，不能把变更步长后的结果当原样重测。

后续wide协议具有不同结构、方向数、窗口及聚合方式，必须按来源注明。例如double-long的checkpoint-metrics.csv是20结构×36方向、720 residual的算术均值；不能与原八点se-taylor-v1或其他wide几何汇总混用，更不能与傅里叶RMS直接比较绝对数值。

## 使用限制与历史入口

较小DTR不保证J更准确；DTR对扰动窗口敏感，不凭它单独作物理判定或普遍的基函数排名。验证MAE与J各按原数据划分、物理定义及报告口径另报，假想扰动没有对应的DFT精度标签。

[已完成的24点基组比较](../../experiments/basis-size-comparison-20260929/results.md)保留当时MAE/DTR双目标描述；该比较没有MAE gate，不再宣称“MAE≤1.20×最优”是全局通用准入标准。更早v3-gated评估的1.20门槛仅属于其历史实验。傅里叶分析也不再被归为当前主指标的辅助项。

历史DTR实现为 code/evaluation/smoothness/{inputs,infer,metrics,score}.py；保留提交入口用于重现既有协议，代码和archive中的旧定义不构成另一套现行科学依据。当前实验生命周期见[实验索引](../../experiments/INDEX.md)。
