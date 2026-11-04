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

## 协议修正 2

本节依据用户2026-11-04最新授权，在评估开始前修订并重新冻结；此前版本及SHA256保留为 predeclared-before-revision2.*。本节覆盖前节“不得豁免checkpoint保存配置”的旧停止规则，科学能垒判据不变。

允许差异白名单：seed及其派生随机流、checkpoint保存相关字段（latest、latest_interval等）、日志与输出路径。白名单以外的任何训练配置差异立即停止。run-local split路径只在实际split内容完全相同时视为位置差异；split内容不得不同。检查证据见config-whitelist-check.json，未改写任何原始train.toml。

两端必须同类checkpoint：路径A均为latest周期点epoch712/1246；路径B均为best，seed42 epoch661、seed43 epoch658。逐一确认params和states目录存在，并核实所选best是训练日志全程最低Val-Loss对应epoch；任何缺失立即停止。

补充整体和逐顶层模块的norm_A、norm_B及cosine_similarity=<θ_A,θ_B>/(norm_A*norm_B)。所有参数实数；使用float64累加，不对齐、置零或改变参数树。

端点复现分清两种指标：训练日志为前向原始（未厄米后处理）验证MAE，SWA主指标为厄米后处理后有效监督复数矩阵元的结构平均H MAE。端点推理同时观察原始model(batch)输出并按实际batch的label/mask计算native验证MAE，前向不做参数更新；与已记录Val-Loss逐端点比较，容许fp32训练到fp64推理的数值误差为rtol=0.001、atol=1e-9 eV（在任何新推理前声明）。已有同口径后处理验证MAE（SWA epoch1246=2.8064154358110557e-5 eV）另用同一容差交叉检查。不以新测原模型值替代已有记录，不用后处理改善量放宽门槛。若原始前向指标不能匹配则停止全部中间点评估并报告。

两路径均bs1、by_structure；推理配置复制各自train.toml的完整data.dataloader设置，不改变归一化。复用SWA infer指标与带能量求解；在端点门槛阶段仅提交4端点的完整验证集（两个50结构chunk），通过后才提交其它chunk、中间点与冻结J评估。冻结J只复用既有DFT参考及SWA冻结场求解/收敛检查，不运行DFT计算；不评估任务范围外的转矩/tangent响应。J1、J2、J3及J13的模型/DFT四结构均值之比均单独报告；J13用于主曲线，J1/J2/J3为辅助曲线。

## 协议修正 3

用户授权的本次修正发生在任何中间点评估之前。单一Slurm诊断作业直接读取四个原始checkpoint，以本实验同一评估脚本得到的400个验证结构逐值结果，与重建端点完全一致；证据见endpoint-original-exact-check.json与endpoint-metric-diagnosis.md。

端点复现参照改为同一评估脚本直接作用于原始checkpoint的结果，容差为逐值完全一致，不使用近似容差。全部α点（含端点）统一使用同一评估脚本、bs1/by_structure、完整dataloader设置、fp64、规定磁矩截断，以及厄米后处理后的有效监督复数矩阵元结构平均H MAE。所有中间点仅在本节冻结并核验SHA256后提交。

训练日志Val-Loss降为参考信息；在报告列出它与正式H MAE的差值和1b口径解释。1b按原生训练验证函数、原始磁矩和fp32尝试复现，判定相对差<0.01%；未能复现的端点保留为未解释差异，不阻止已通过1a的插值实验。不以放宽容差消除差异。

本节替代协议修正2中以日志Val-Loss作为放行参照的规定；原科学能垒阈值、states政策、材料和seed范围全部不变。1a不一致必须停止；本次1a已通过。旧版预声明和停止记录永久保留。
