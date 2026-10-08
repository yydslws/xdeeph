# Spectral smoothness — S0 / spec-rough-v1

2026-10-08：S0 实现纯 NumPy 的频谱、分区、曲线指标、结构聚合和配对比较。
代码在 `code/evaluation/spectral/`，测试在
`code/tests/current/test_spectral_smoothness.py`。运行时仅使用 NumPy 和标准库，
无推理、HDF5 读取、模型加载或 Slurm 提交。

本阶段不读取旧预测，不进入 S1–S6，不选择或冻结正式 K、平台区间。
`spec-rough-v1` 为独立实验协议；不改 `se-taylor-v1`、历史代码/测试/结果、
HANDOFF 或持久科研数据。

## 历史 Fourier 结果的适用性

旧 `code/analysis/directional_metric_benchmark.py:fourier_metrics` 对复数 Hamiltonian
使用完整 FFT，却按数组下标 `energy[high_cutoff:]` 选择高频。末尾的负一阶、
负二阶等低频因此被错误计入高频。复数 `(1+1j)*cos(theta)` 的旧高频占比
是 **0.5**；纯负一阶复指数甚至返回 **1.0**。新模块按真实的 `|k|` 选择，
复数 cos 在 K=4 时的高阶占比应低于 `1e-12`。

旧复数完整谱重建调用 `irfft`，其输入应为实信号的一侧谱，不能正确重建任意
复数响应。上述旧高频占比和复数重建残差不能作为科学依据。旧 entropy 对完整
复数谱使用有符号频率分箱，与本协议合并绝对阶的分箱不同；不把这一差异本身
误称为 FFT 错误，但旧 entropy 不作为本协议依据。

涉及历史结果目录为
`results/<material>/directional-metric-benchmark-capacity-scan-20260930/`。
这些文件全部保留原状，后续重新分析必须写独立结果。

## 频谱与诊断接口

从 `evaluation.spectral` 导入以下接口（项目 `code/` 应位于 PYTHONPATH）：

| 接口 | 输入与输出 |
| --- | --- |
| `power_spectrum(trajectory, angles_deg)` | `(72, ...)` 或 `(73, ...)` 响应；返回 `power`、`orders`、`signed_orders`、`signed_power`、`closure_error`、`element_count`、可用状态 |
| `replicate_spectra(a, b, angles_deg)` | 对齐的两次响应；返回 `P`、`N`、各重复闭合误差、0° 重复差及可用状态 |
| `curve_metrics(P, N, *, K, plateau_band)` | 长度 37 的非负实功率数组；返回 E、内部 ρ 候选值、γ、能量占比、平台比及状态 |
| `partition_masks(edge_index, edge_attr, edge_key, target_index, shape_mask, *, tolerance=1e-5)` | 图几何与有效元素掩码；返回四种 `(edges, positions)` 布尔掩码 |

角度必须依次为 `0, 5, ..., 355`，可另有最后一个明确的 360° 点。
角度验证绝对容差为 `1e-10` 度；闭合点永远不进入 FFT。
响应需有限且数值化，先提升到 complex128，避免整数差值或 float32 计算精度
影响分析。闭合误差为 360° 与 0° 响应之差的 Frobenius 范数。

每个元素的系数为 `c_k = fft(h)_k / 72`，使用 `fftfreq(72)*72` 得到
`0,...,35,-36,...,-1` 的实际阶数。先跨矩阵元素求 `|c_k|²`，再按 `|k|` 合并。
`power[0]` 为 DC，指标不含 DC；第 36 阶 Nyquist 只有一个 FFT bin，只计一次。
总功率满足 Parseval：谱功率之和等于响应逐角度平方范数的均值。

重复的信号及噪声谱定义为：

```text
P = (power(a) + power(b)) / 2
N = power(a-b) / 2
E(K) = sum(P[K+1:]) / sum(N[K+1:])
rho_candidate(K) = max(0, sum(P[K+1:]) - sum(N[K+1:])) / sum(P[1:])
```

两次重复应独立且噪声分布可比。数组接口验证形状及共享角度；它不能识别被
悄悄重排的矩阵元素。调用者必须根据预测元数据验证边、矩阵元素、结构与路径
身份和顺序一致后再传入。`zero_repeat_difference` 为 `||a(0)-b(0)||_F`，
用于与两次 `closure_error_a/b` 对照，不作为额外噪声归一化。

K 必须为 0–35 的整数，高阶严格取 `|k|>K`。
`plateau_band=(start,end)` 为含端点的 1–35 阶范围，排除 Nyquist。
平台均值比 `mean(P)/mean(N)` 超出 `[1/3,3]` 时 `plateau_flag=True`。
合并谱的白噪声在 1–35 阶近似平坦；Nyquist 只有单 bin，期望功率为其他
双 bin 阶数的一半，所以测试与平台诊断不能把它当成普通双频阶。

γ 取首次 `P<3N` 的阶数为 `k_knee`，仅拟合其之前的连续正阶数：
`log(P)` 对阶数的线性斜率绝对值。DC、Nyquist 排除，至少三个正功率点；
无交点、拟合点不足或拟合区间存在非正功率时，γ 留空并附原因。
前两阶能量集中度为 `sum(P[1:3])/sum(P[1:])`，仅描述响应形状。

## 分区与不可用情形

沿用现有边的 canonical 规则：
`(R_x,R_y,R_z,i,j) <= (-R_x,-R_y,-R_z,j,i)`，每条边必须有反向边。
full 包含 canonical 边；onsite 为同原子且半径不超过容差的边；hopping 为其余
canonical 边，包含非零距离的周期自连接。near-target 包含任一端连接目标
原子的 canonical 边以及目标 onsite，不额外加距离截断。默认主分区为
`PRIMARY_PARTITION="near-target"`，正式选择仍需 S3 试点冻结。
`target_index` 与 `edge_index` 使用同一索引体系；所有分区与 `shape_mask`
相交以排除 padding。

非有限输入、错误角度、非法功率数组、非法参数、缺失反向边、重复边及非二值
有效掩码抛出 `ValueError`。空分区的 spectrum 返回
`status="unavailable", reason="empty_partition"`；调用者应保留此状态。
裸零功率数组不能区分空分区与常量响应，`curve_metrics` 对其报告
`no_directional_response`（无方向响应）。

高阶噪声分母为零时报告 `noise_not_estimated`（噪声未估出），E 留空，
内部可计算的 `rho_candidate` 仍保留，但不能公开解释为检测到的粗糙度。
平台噪声均值为零时平台比及标记留空。没有 epsilon 分母修补；溢出输入
拒绝或返回不可用比值。可用字段独立保留，例如 E 不可用时仍可有能量占比。

## 聚合与配对比较

`aggregate_curves(rows, *, samples=10000, seed=42)` 返回每个
`model_id × partition` 的汇总列表。每条 row 是 `curve_metrics` 的输出，
附非空字符串 `model_id, partition, structure_id, path_id`。
空分区状态需从 `replicate_spectra` 覆盖到 row；详见下方示例。

每组必须恰好四个结构，每结构具有相同两条路径，八条曲线不能重复或缺失，
且 protocol、K 和平台区间一致。结构或路径不完整时拒绝聚合；完整组中任一
曲线不可用，整组结果不可用，不删除该曲线后算中位数。

点估计为八条曲线中位数。bootstrap 有放回抽取四个结构，每次保留被抽结构的
两条路径，再对八条曲线取中位数；95% CI 采用 2.5%/97.5% 分位数。
默认 10,000 次，随机种子 42，按排序后的结构/路径对齐，因此不依赖输入行序。
`E_ci[0]>1` 才令 `detected=True` 并公开 `rho/rho_ci`。否则内部
`rho_candidate/rho_candidate_ci` 保留，公开值为 `None`，
`rho_status="below_detection_limit"`（低于检测限）。

`paired_compare(first, second, *, samples=10000, seed=42)` 接受两个单一
模型/分区的完整组；必须具有相同结构、路径、分区、K、平台区间。
比较方向为 first minus second；使用同一结构重采样索引分别计算中位数，
再取差。差值 CI 不含零才显著。ρ 候选差始终供内部使用，仅双方均通过检测
门槛才公开 `rho_difference/rho_difference_ci/rho_significant`；否则公开值留空。
调用者负责确保材料、stage、budget 及推理设置可比较，不跨组解释差异。

以下 K=4 与平台 20–35 **仅是接口示例/合成测试参数，不是正式冻结值**：

```python
from evaluation.spectral import replicate_spectra, curve_metrics, aggregate_curves

spectra = replicate_spectra(a, b, angles_deg)  # 已按同一分区取有效元素
row = {
    "model_id": model_id, "partition": "near-target",
    "structure_id": structure_id, "path_id": path_id,
    **curve_metrics(spectra["P"], spectra["N"], K=4, plateau_band=(20, 35)),
    "closure_error_a": spectra["closure_error_a"],
    "closure_error_b": spectra["closure_error_b"],
    "zero_repeat_difference": spectra["zero_repeat_difference"],
}
if spectra["status"] != "available":
    row.update(status=spectra["status"], reason=spectra["reason"])
# 收集同模型、同分区的四结构 x 两路径 rows 后：
summary = aggregate_curves(rows)[0]
```

## 验证与科学限制

在项目根目录运行（全部为合成 CPU 测试，不运行模型）：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=code /share/lws/environments/deeph/bin/python -m unittest tests.current.test_spectral_smoothness tests.current.test_directional_metric_benchmark tests.current.test_new_benchmark_evaluation tests.smoothness.test_benchmark_score -v
```

测试覆盖已知复谐波、正负阶、Nyquist、Parseval、旧 0.5 回归、闭合点隔离、
固定 seed 的白噪声、光滑/高阶信号加噪声、分区/padding、无噪声/无响应、
γ、平台标记、输入校验、结构重采样、检测门槛和配对差。

2026-10-08 验收：上述命令共运行 **42 项测试，全部通过、无跳过**，其中新增
谱模块测试 22 项、现有 benchmark 相关测试 20 项。独立回归输出为旧复数 cos
高频占比 `0.5`，新模块 K=4 高阶占比 `5.385906817824474e-32`。

重复差只能估计重复间变化，不能识别两次共享的确定性误差或偏差。
结构 bootstrap 的 CI 描述当前结构样本的变异，不覆盖全部推理噪声不确定性，
四结构也不足以支持普适性推断。S0 测试验证公式与实现，不证明正式模型响应
的可测性；K 与平台区间仍须在 S3 按试点结果冻结。
