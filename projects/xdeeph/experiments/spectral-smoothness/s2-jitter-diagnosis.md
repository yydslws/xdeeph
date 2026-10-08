# S2 NiBr2 G96-long / 256：高阶平台与微角度诊断

仅诊断已有第一大圆与独立新增推理；不修改 S2/S3b、旧结果、模型或 HANDOFF，不选择 K、不冻结平台参数。

## 已有三重复的逐边谱（CPU）

72 个独立角度使用 FFT/72，按 |k| 合并，闭合点排除，Nyquist 只计一次。按 canonical 边排除 padding。
Pedge=(Pa+Pb+Pc)/3；Nedge=(P(a−b)+P(a−c)+P(b−c))/6，即三对噪声谱的平均。
本诊断依用户要求固定观察 20–36 阶，不是正式 K 或平台区间。高阶超额为每条边 max(0,Σ20..36(P−N))，另保留未截断值。
按正超额排序，前 10% 边数向上取整；比值分母为零时留空，不加 epsilon。

| 分区 | canonical 边数 | 高阶 P | 高阶 N | P/N | 前 10% 边数 | 超额贡献 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| onsite | 27 | 1.02979e-08 | 9.00357e-09 | 1.14376 | 3 | 36.165% |
| hopping | 513 | 1.56958e-08 | 1.33e-09 | 11.8013 | 52 | 89.6144% |
| near-target | 31 | 8.03394e-09 | 2.42652e-10 | 33.1088 | 4 | 52.0729% |

| 分区 | 高阶 P 均值/阶 | 高阶 N 均值/阶 | P 均值/矩阵元/阶 | sqrt(2Σ高阶 P) |
| --- | ---: | ---: | ---: | ---: |
| onsite | 6.05761e-10 | 5.29622e-10 | 1.83297e-14 | 0.000143513 |
| hopping | 9.2328e-10 | 7.82355e-11 | 1.44066e-15 | 0.000177177 |
| near-target | 4.72585e-10 | 1.42737e-11 | 1.52329e-14 | 0.000126759 |

## 边分组与最大贡献边

边长按固定 1 Å 区间分组；原子种类来自输入 x 的原子序数（Ni=28，Br=35）；R 直接取 canonical edge_key 的晶格平移。各分区内独立求和，near-target 与 hopping 有重叠，不能相加。
详见 edge_power.csv、edge_spectra.csv、groups.csv。

| 边索引 | 原子 i/j（0-based） | 种类 | 长度 Å | R | 连接目标 | 正超额功率 |
| --- | --- | --- | ---: | --- | --- | ---: |
| 280 | 0/19 | Br-Ni | 2.57155 | 0,0,0 | True | 1.3511e-09 |
| 278 | 0/18 | Br-Ni | 2.57155 | 0,0,0 | True | 9.76152e-10 |
| 163 | 0/15 | Br-Ni | 2.57155 | 0,-1,0 | True | 8.94879e-10 |

| 分区 | 分组方式 | 组 | 边数 | 正超额占比 |
| --- | --- | --- | ---: | ---: |
| hopping | length_bin_A | 3–4 | 108 | 45.483% |
| hopping | length_bin_A | 2–3 | 54 | 43.342% |
| hopping | length_bin_A | 4–5 | 54 | 10.794% |
| hopping | length_bin_A | 5–6 | 135 | 0.358% |
| hopping | length_bin_A | 6–7 | 108 | 0.022% |
| hopping | length_bin_A | 7–8 | 54 | 0.000% |
| hopping | species | Br-Ni | 216 | 54.149% |
| hopping | species | Br-Br | 270 | 40.982% |
| hopping | species | Ni-Ni | 27 | 4.869% |
| hopping | connects_target | True | 30 | 53.154% |
| hopping | connects_target | False | 483 | 46.846% |
| hopping | R | 0,0,0 | 239 | 62.942% |
| hopping | R | 0,-1,0 | 112 | 16.116% |
| hopping | R | -1,0,0 | 112 | 11.322% |
| hopping | R | -1,-1,0 | 45 | 9.618% |
| hopping | R | -1,1,0 | 5 | 0.002% |
| near-target | length_bin_A | 2–3 | 6 | 69.288% |
| near-target | length_bin_A | 4–5 | 6 | 19.792% |
| near-target | length_bin_A | 3–4 | 6 | 8.924% |
| near-target | length_bin_A | 0–1 | 1 | 1.993% |
| near-target | length_bin_A | 5–6 | 12 | 0.003% |
| near-target | species | Br-Ni | 24 | 89.083% |
| near-target | species | Ni-Ni | 7 | 10.917% |
| near-target | connects_target | True | 31 | 100.000% |
| near-target | R | 0,0,0 | 14 | 53.919% |
| near-target | R | 0,-1,0 | 7 | 24.537% |
| near-target | R | -1,-1,0 | 7 | 16.590% |
| near-target | R | -1,0,0 | 3 | 4.954% |

每个分区的前三条边各选择正高阶超额最大的三个有效矩阵元，画出实部、虚部、0–120° 放大图及 |k|≥20 高频分量；a/b/c 全部叠加。选取规则仅用于定位抖动，不能代表所有矩阵元。

已逐图检查边 280、278、163 的九个矩阵元：实/虚部在全圈及 0–120° 的原始尺度上均呈平滑、近正弦变化，a/b/c 几乎重合，没有肉眼可见的大幅全程锯齿。高频重建实部约 1e−5 量级，三重复仍近乎重合，边 280 在约 20° 和 200° 附近出现局部尖峰，边 278 主要在约 10°，边 163 在约 5–15° 与 180–190°。这是局部高频结构而非均匀的大幅锯齿；高通重建可能含滤波振铃，不能由此直接认定原始曲线有跳变。微角度实验仍需区分稳定跳变、推理噪声及输入量化。
![edge 280](/share/lws/projects/xdeeph/results/NiBr2/spec-rough-v1-s2-jitter-diagnosis/capacity-scan-gaussian-n96-long/256/cpu/figures/edge-280.png)
![edge 278](/share/lws/projects/xdeeph/results/NiBr2/spec-rough-v1-s2-jitter-diagnosis/capacity-scan-gaussian-n96-long/256/cpu/figures/edge-278.png)
![edge 163](/share/lws/projects/xdeeph/results/NiBr2/spec-rough-v1-s2-jitter-diagnosis/capacity-scan-gaussian-n96-long/256/cpu/figures/edge-163.png)

## 微角度与精度复测

θ=0°、90°、200°，δ=1e−4°、1e−3°、1e−2°、1e−1°，每个 θ±δ 状态独立 a/b 推理，共 24×2=48 个原始预测。模长字段及非目标磁矩行保持字节不变；微角度序列沿用 S2 第一大圆及实际 0° 磁矩。
输入 magmom 保留 float32，与 S2 一致；micro_input_audit.csv 报告序列化后的真实 ± 两点分离，避免把输入角度量化误认成确定性输出抖动。
报告 D=‖H(θ+δ)−H(θ−δ)‖F 的 a/b 各自值、平均输出之差、两端重复差和变化量重复噪声。相邻十倍 δ 的 D 比值约 0.1（局部 log slope≈1）支持线性缩放；比值接近 1 提示底线，但需同时检查重复差、输入量化与局部导数。
高阶平台高度是功率量纲；与微角度范数比较时列出 sqrt(2Σ20..36 P) 及正超额对应代理量，作为高频随机相位/去相关两点的 RMS 尺度，不是微角度处噪声的精确预测。Nyquist 是单频点，其期望功率约普通折叠频阶的一半，因此同时提供各阶谱和按元素归一化平台功率。
小 δ 底线本身不能证明确定性：若 a/b 重复差也同量级，包含推理噪声；只有重复间稳定的跳变才支持共享确定性成分。

A1 同 checkpoint 的 N3 fp64 已成功，10 个原始输出均为 complex128，运行记录 JAX_ENABLE_X64=true；安排第一大圆 73 点单次 fp64 推理，输入直接只读复用 S2 的同一图。fp64_A1_evidence.json 保存证据/hash。
GPU 第二部分尚未完成，当前不能给微角度底线或 fp64 平台变化结论。

本次接续核验时，S2 三模型均已完成，S3b 已开始运行；因此保留已提交的诊断依赖，按用户允许的备选顺序在 S3b 后运行，不更改 S3b 作业或重复提交。`micro-a → micro-b → fp64-full` 完成后，已排队的 CPU collector 将计算三个分区的微角度缩放、重复噪声和 fp64 高频功率，并更新本报告；排队状态不计作 GPU 实验完成。

| 新增 job | job ID | 状态数 | 依赖 |
| --- | --- | ---: | --- |
| micro-a | 16473 | 24 | afterany:16471:16469 |
| micro-b | 16475 | 24 | afterok:16473 |
| fp64-full | 16477 | 73 | afterok:16475 |
| CPU analysis | 16479 | — | afterany 全部新增推理 |

独立结果目录：`/share/lws/projects/xdeeph/results/NiBr2/spec-rough-v1-s2-jitter-diagnosis/capacity-scan-gaussian-n96-long/256`。完整加载顺序、字段/矩阵布局与 SHA-256 溯源随 CSV 保存。重复差不能识别共享确定性误差；三对噪声因共享重复不是三个独立样本，不构造虚假的校准置信区间。

## 验证与复现

针对性 CPU 测试 5/5 通过，包括高阶复指数/三对噪声定义、闭合点排除、微角度模长和真实间距、线性/底线合成响应，以及 48 微角度 + 73 fp64 合成 HDF5 全流程。219 个 S2 a/b/c 原始预测 SHA-256 复核通过。

接续复核再次通过 5 项测试，并从现有原始预测缓存重新计算全部 540 条 canonical 边的谱，逐边 P/N 与已有诊断 CSV 完全一致；219 个原始预测 hash、S2 原始 manifest/analysis/spectra、S2/S3 实现、S3 submission 与 HANDOFF 的保护 hash 均一致。将谱分析提升至 complex128 后，三个分区高阶 P/N 总量相对已有统计变化均小于 4.4e−8，不影响集中度结论。A1 相同 checkpoint 的 10 个 complex128 输出及实际精度配置再次核实。独立核验记录：[continuation-verification.json](/share/lws/projects/xdeeph/results/NiBr2/spec-rough-v1-s2-jitter-diagnosis/capacity-scan-gaussian-n96-long/256/continuation-verification.json)；没有覆盖旧 CSV、旧原始预测或 S2/S3b 状态。

实现与测试：`code/evaluation/spectral_jitter.py`、`code/tests/current/test_spectral_jitter.py`。
测试日志：`tmp/spectral-jitter-tests.log`；CPU、准备、提交日志：`tmp/spectral-jitter-{cpu,prepare,submit}.log`。

```bash
PYTHONPATH=code JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 /share/lws/environments/deeph/bin/python -m unittest discover -s code/tests/current -p test_spectral_jitter.py -v
```
