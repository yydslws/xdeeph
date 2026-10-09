# NiBr2 全500结构的DFT标签审计

单位：**原始单位（推断为 eV）**。本项只读取DFT标签、overlap、几何、磁矩和保存split，不读取模型预测；复用的120个能谱也是独立DFT标签广义本征值。另380个结构只用CPU计算。原标签未改写。

## Ni onsite 3s/3p对角元

固定空间索引0、3–5，各Ni原子、各空间轨道、两个自旋分量单独统计，500结构各一值。z=(对角元−该通道500结构中位数)/样本标准差(ddof=1)。此处标准差使用全部500结构，没有先去掉离群点；大异常会抬高标准差。Ni3s/3p是按用户指定空间索引命名。对角元虚部最大值见geometry-overlap-invariance.json。

| 结构 | 最大abs(z) | 对应Ni原子（0起） | 空间索引 | 自旋 | 有符号z | abs(z)>5的通道数 |
| --- | --- | --- | --- | --- | --- | --- |
| 129 | 1.685325 | 5 | 3 | 0 | 1.685325 | 0 |
| 243 | 1.435608 | 2 | 3 | 0 | 1.435608 | 0 |
| 470 | 1.651214 | 6 | 3 | 1 | 1.651214 | 0 |
| 181 | 1.781017 | 0 | 3 | 1 | 1.781017 | 0 |

完整288个目标结构通道的数值、偏离中位数及标准差倍数见 [onsite-target-deviations.csv](onsite-target-deviations.csv)；全部36000个原始通道值见 [onsite-all500.csv](onsite-all500.csv)。

![onsite-index0-spin0-distribution.png](onsite-index0-spin0-distribution.png)

![onsite-index0-spin1-distribution.png](onsite-index0-spin1-distribution.png)

![onsite-index3-spin0-distribution.png](onsite-index3-spin0-distribution.png)

![onsite-index3-spin1-distribution.png](onsite-index3-spin1-distribution.png)

![onsite-index4-spin0-distribution.png](onsite-index4-spin0-distribution.png)

![onsite-index4-spin1-distribution.png](onsite-index4-spin1-distribution.png)

![onsite-index5-spin0-distribution.png](onsite-index5-spin0-distribution.png)

![onsite-index5-spin1-distribution.png](onsite-index5-spin1-distribution.png)

## 4×4 DFT标签能带和

每个结构使用原标签H和S，16个k点等权；半芯态为排序能带1–72，价带109–288。MAD=median(abs(E−median(E)))，严格使用原始MAD、不乘1.4826；阈值abs(E−中位数)>5MAD。离群集合为两个区间判据的并集，只判定一次，不迭代扩大剔除集。

| 区间 | 500结构中位数 | 原始MAD | 5MAD阈值 | 离群结构数 | train/validate/test |
| --- | --- | --- | --- | --- | --- |
| semicore | -5770.761 | 0.147236 | 0.7361802 | 14 | {'train': 7, 'validate': 4, 'test': 3} |
| valence | -1668.833 | 0.166612 | 0.8330598 | 12 | {'train': 6, 'validate': 4, 'test': 2} |

![band energy MAD](band-energy-MAD-distributions.png)

全部DFT离群结构及原split归属：

| 结构 | 划分 | 半芯态和 | 半芯态absMAD倍数 | 价带和 | 价带absMAD倍数 | 触发区间 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | train | -5769.924 | 5.681296 | -1667.901 | 5.595238 | 半芯态 价带 |
| 120 | train | -5769.746 | 6.89253 | -1667.711 | 6.733252 | 半芯态 价带 |
| 129 | validate | -5769.797 | 6.547563 | -1667.756 | 6.464539 | 半芯态 价带 |
| 152 | train | -5769.961 | 5.430218 | -1667.948 | 5.312784 | 半芯态 价带 |
| 181 | validate | -5769.999 | 5.169916 | -1667.996 | 5.025413 | 半芯态 价带 |
| 200 | train | -5770.021 | 5.024869 | -1668.017 | 4.899156 | 半芯态  |
| 214 | test | -5769.892 | 5.899357 | -1667.863 | 5.823345 | 半芯态 价带 |
| 243 | validate | -5769.903 | 5.824724 | -1667.875 | 5.753102 | 半芯态 价带 |
| 264 | test | -5769.961 | 5.428271 | -1667.955 | 5.273012 | 半芯态 价带 |
| 277 | test | -5770.024 | 5.004124 | -1668.012 | 4.9307 | 半芯态  |
| 305 | train | -5769.725 | 7.031914 | -1667.674 | 6.955431 | 半芯态 价带 |
| 381 | train | -5769.882 | 5.967119 | -1667.843 | 5.939556 | 半芯态 价带 |
| 430 | train | -5769.868 | 6.063079 | -1667.832 | 6.006767 | 半芯态 价带 |
| 470 | validate | -5769.956 | 5.466038 | -1667.938 | 5.371144 | 半芯态 价带 |

129、243、470、181的DFT标签能带统计：

| 结构 | 半芯态和 | 半芯态absMAD倍数 | 价带和 | 价带absMAD倍数 | DFT离群 |
| --- | --- | --- | --- | --- | --- |
| 129 | -5769.797 | 6.547563 | -1667.756 | 6.464539 | True |
| 243 | -5769.903 | 5.824724 | -1667.875 | 5.753102 | True |
| 470 | -5769.956 | 5.466038 | -1667.938 | 5.371144 | True |
| 181 | -5769.999 | 5.169916 | -1667.996 | 5.025413 | True |

[完整500结构能带和](band-energy-all500.csv)、[离群清单](DFT-outliers.csv)。离群是DFT标签数据层面的分布异常，说明模型共有的大误差不能仅归因于模型容量；它不能单独证明DFT计算错误或标签损坏。要确认错误标签需原始SCF收敛、赝势、能量参考和磁约束记录；本缓存未提供这些记录，未补造。
