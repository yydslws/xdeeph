# A1 最终结果

| 材料 / 模型 | N0 指定结构最大相对差 | 低噪声候选（full/onsite/hopping 均≤10⁻⁶） | A0 近似中位数 | A0 N0实测σ中位数 | N6 full最大平均偏移 |
|---|---:|---|---:|---:|---:|
| CrI3 / capacity-scan-gaussian-n160-long | 1.65766e-07 | N2 | 1.13537 | 1.16704 | 0.0421773 |
| CrI3 / capacity-scan-bessel-n12-long | 1.61043e-07 | N2 | 1.04787 | 1.06273 | 0.0283544 |
| NiBr2 / capacity-scan-gaussian-n96-long | 2.44578e-07 | N2 | 2.06995 | 2.18177 | 0.0191006 |
| NiBr2 / retrain-20261002-basis-gaussian-default128-long | 6.09456e-07 | N2 | 1.42716 | 1.54045 | 0.0172506 |
| NiBr2 / capacity-scan-gaussian-n160-long | 1.49316e-07 | N2 | 4.41516 | 4.92075 | 0.0159622 |

一句话结论：N2 deterministic_ops 在 5/5 个模型消除了可检出的重复差异，支持 GPU 数值非确定性解释，N6批处理的full平均预测最大偏移达4.22%，NiBr2端点物理输入字节一致且平均输出差≤1.68e-07；40点N0实测σ的跨运行A0校准仍不单独证明物理信号。

## 设置、证据与限制

- N0 每模型四正式结构各十份；其他设置按指定结构至少十份。noise.csv 给出全部设置及 onsite/hopping 的均值、最大相对差、最大绝对差和 σ。
- N1 为十个独立进程，输入包含相同 structure_id；N0/N2–N6 为同进程重复物理张量，structure_id 仅用于输出路由。
- σ²=Σ Var(H_entry,ddof=1)，使用 complex128 计算实部和虚部联合方差；先减去第一份预测以避免 fp64 均值累加导致假方差，逐元素 std 与 mean 均保留。
- cross-setting-means.csv 检查 N6 与 N0 的平均输出差异，同时保存所有其他设置的差异；改变 diffusion/symmetrize 的 N5 仅作诊断，不列为替代正式设置。
- N6 保持 by_structure sampler；batch_size 2/4 是有效批处理测试，edge_budget 字段在此 sampler 下可能不生效，其结果不用于证明 by_edge padding 的行为。
- N6 若任一主要分区的平均输出相对 N0 偏移>10⁻⁶，将其视为批处理敏感性诊断并排除推荐；尚未定位供应商推理内部的具体实现原因。
- batch-record-diagnostics.csv 逐输入记录报告相对 N0 的偏移；实际采样批次成员未知，不能按输入文件次序认定末批位置或把系统性差异解释为独立同方差随机噪声。
- runtime-verification.json 明确记录每次推理 checkpoint epoch/hash、输入 hash、float_type、实际输出 dtype、实际 x64、XLA_FLAGS、其他环境变量、节点和 job id。
- 失败或不支持的设置在 failure-diagnostics.json 中如实记录，不修改训练环境。未成功的设置不能声称取得十次预测或满足低噪声阈值。
- N0实测 σ 来自新的 patched 推理，历史 R 保持不变：A0 表为跨运行校准，与旧差值近似并列；不自动判定历史残差的物理意义。
- GPU 作业因原节点资源占用迁至 qdd10nb24a04g1（已实测 RTX 5090，运行环境与项目路径可访问）；CPU 参考在 qdd10nb24a10g1，GPU/CPU 对照包含节点差异，调整记录见 gpu-node-amendment.json。
- 若 σ=0，只表示十次重复未检测到变化，A0 新比值留空，不用无穷大宣称真实信号。
- NiBr2 原始 zero-a/b/c 和 0°/360° 物理输入已逐字段核验；球坐标表示可能与 zero 相差 360°，笛卡尔向量差另行报告。closure.csv 比较 0°、360°、伪360° 的十重复平均输出，原始预测可供 S2 复用。
- 低噪声候选仅在本次指定结构验证；特别是独立进程同 seed 的精确重复不证明在同一进程遍历扰动态也无噪声。
- N0独立同方差噪声公式仍是条件模型；十次重复不足以确认全矩阵协方差和扰动态噪声的平稳性。
- 噪声下降定位到推理执行方式；未对加密供应商内核逐算子追踪，不能声称已经定位具体的原子归约算子。
- 默认GPU的full最大相对重复差为6.59e-07；CPU在5/5模型、独立进程在0/5模型未检出重复差异。独立进程不是已验证有效的降噪方式。
- n0-statistics-independent-verification.json 使用200份原始预测按成对差恒等式复核20个结构的σ，最大相对差约5.3×10⁻¹⁵；8项针对性统计/输入/读取测试及7项原评分测试通过。
- 已有 checkpoint、split、正式 se-taylor-v1、A0结果、HANDOFF 与原始科研数据保留；只完成 A1，不开始 A2 或全圈 S2。
