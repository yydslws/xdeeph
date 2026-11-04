# 权重空间线性插值预声明

实验：weight-interpolation-20261104-v1。仅 NiBr2；不训练、不微调、不运行 DFT，不评估 DTR。全部新产物写入本实验目录，既有 checkpoint 只读。本文件在任何新模型推理或评估前写入并记录 SHA256，此后不修改。

## 路径与构建

A：SWA build-v2.py 的 SRC，double-long 周期 epoch712 → epoch1246。
B：NiBr2-G96-long（seed42）→ NiBr2-G96-long-seed43，来源见 endpoints.json；seed42 通过 control/mappings/models.json 的正式 model_id 核实，seed43 注册表未收录，采用已有实验 control/models.json 的明确路径，不递归扫描。
α = 0,0.1,…,1.0；θ(α)=(1−α)θ_A+αθ_B。
构建前叶路径、树结构、shape、dtype 必须完全相同，不允许对齐或补零。使用 orbax StandardCheckpointer，复用 SWA restore/save_tree/inspect 方法。states 固定为该路径端点 A 的优化器状态；无前向归一化运行统计量。模型仅写入本实验 models/。
α=0/1 必须逐叶与原 params 完全一致并记录 SHA256，且完整验证集 MAE 在原评估协议下复现已有记录；不通过则停止，不评估中间点。训练日志 Val-Loss 与后处理 H MAE 不擅自视为同一指标。

## 协议修正

用户已确认原提示词“不要改用 bs1”为错误表述，作废。
1. 推理 batch_size 及对应 dataloader 设置按端点训练时的真实配置，并与已记录 MAE 的评估协议一致。路径 A 已核实 bs1，保持 bs1，沿用 SWA evaluate.py。
2. 路径 B 先核实两份 train.toml：两者 batch_size 及除 seed 以外的全部训练配置必须一致；任何不一致（含 batch_size）立即停止并报告，不做插值。两者均 bs1 则保持 bs1；两者均 >1 则使用训练分组，即 bs4-model-fix-check 方法 a，不改用 bs1。不擅自豁免 checkpoint 保存配置的差异。
3. 端点复现要求不变。
4. 每条路径的报告注明 batch 协议与 train.toml 的来源路径。

推理前使用 code/common/moment_clip.py 按各自 split 的训练范围截断磁矩，保存 clipped-moments.json。复用 SWA evaluate.py 与 swa-mae-energy-*、swa-response-* 提交资源模板；评估完整验证 H MAE、带能量及四结构冻结 J。禁止因未完成而填入指标。

## 判据

每条路径 B = max_α[MAE(α)−((1−α)MAE(0)+αMAE(1))] / ((MAE(0)+MAE(1))/2。
B < 0.10：线性连通；B > 1.00：存在明显能垒；其余（含边界等号）：弱能垒。
J/DFT 沿 α 单独报告，不参与判定。只有通过端点门槛且11点完整才计算并判定。
权重距离为 ‖θ_A−θ_B‖/‖θ_A‖，同时按 params 顶层模块分组，以 float64/complex128 累加。该距离本身不替代能垒。

## 交付与停止规则

成功完成时报告两条 MAE–α 同图、J/DFT–α 图、指标表和 SWA 比较，并更新 HANDOFF 实验索引。
触发用户停止条件时如实报告停止原因、已完成检查、缺失交付；不生成虚构曲线，不扩大材料或 seed 范围。
