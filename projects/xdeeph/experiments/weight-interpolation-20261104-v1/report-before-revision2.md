结论：路径 A 尚不能按预声明判定线性连通性；路径 B 因 seed42/43 的非 seed 训练配置不一致触发停止条件，本实验未构建插值模型、未开展精度评估。

用户补充要求“两者 batch_size 及除 seed 以外的全部训练配置必须一致；任何不一致立即停止”。完整逐字段对照见 [seed-training-config-diff.json](control/seed-training-config-diff.json)。即使不计运行输出路径及 seed 派生随机流，仍有以下实质配置差异，本次不自行豁免：

| train.toml 字段 | seed42 | seed43 |
|---|---|---|
| process.train.checkpoint.latest | false | true |
| process.train.checkpoint.latest_interval | 100 | 66 |

两份模型的架构、优化器与 dataloader 配置一致，并不足以满足用户“全部训练配置一致”的门槛。上述差异不证明权重插值存在能垒，也不证明精度会下降；这里只执行停止规则。全实验后续构建与推理停止，路径 A 也未继续单独运行。

端点及 batch 协议核实来源：

| 路径 | 端点 A | 端点 B | 真实训练 batch |
|---|---|---|---|
| A（同一轨迹） | double-long latest epoch712 | 同轨迹 latest epoch1246 | 两端 bs1，by_structure |
| B（不同 seed） | NiBr2-G96-long seed42 best epoch661 | NiBr2-G96-long-seed43 best epoch658 | 两端 bs1，by_structure |

路径 A train.toml：`/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model/train.toml`。

路径 B seed42 train.toml：`/share/lws/projects/xdeeph/checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model/train.toml`。

路径 B seed43 train.toml：`/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/train.toml`。

seed42 对应注册表正式 model_id `v3-capacity-scan-gaussian-n96-long-2026-09-30_11-54-00`；seed43 在该注册表中未收录，路径由 `experiments/onsite-shift-train-vs-val-20261027-v1/control/models.json` 与 seed-ensemble 既有记录交叉核实。完整端点、split、dataloader、配置 SHA256 与日志来源见 [endpoints.json](control/endpoints.json)。没有递归搜索 checkpoint。

预声明包含用户的“协议修正”小节，在任何新推理开始前冻结，SHA256：`ce6e00e9573f56cfde1cfe306f0bdef8cd30fae67499047cba762dee6339da8a`。此后未修改。判据仍为 B<0.10 线性连通、B>1.00 明显能垒、其余弱能垒；本次不具备计算 B 的数据。

已实际执行 CPU Slurm 参数检查作业 30929，并写出成功收据 `control/inspection-complete.json`。两条路径两端 params 均为729叶，叶路径、树结构、shape、dtype 完全一致且有限；端点 params 逐叶 SHA256 与整树摘要见 [endpoint-params-sha256.json](control/endpoint-params-sha256.json)。该检查不是构建模型的端点复现检查，后者未执行。

每条路径端点 A 的 states 均为924叶，符合 SWA 已核实的优化器动量及计数路径，不含前向归一化运行统计量；若继续构建，将统一使用该路径端点 A 的 states。

权重距离采用 float64/complex128 累加，结果见 [weight-distance.json](control/weight-distance.json)：

| 路径 | ‖θ_A‖ | ‖θ_A−θ_B‖ | 相对距离 |
|---|---:|---:|---:|
| A | 904.5508569 | 213.5077650 | 0.2360373254 |
| B | 700.3085794 | 974.0294359 | 1.3908574942 |

两份 params 树都只有一个顶层模块 `nn_main_net`，因此按顶层模块分组的距离与整体相同；没有自行改成更深层分组。不同 seed 权重距离较大，本身不能替代 MAE 能垒判定。

评估交付状态：

| 路径 | α | 完整验证 H MAE | 带能量 | 四结构冻结 J/DFT |
|---|---|---|---|---|
| A | 0,0.1,…,1.0 | 未评估 | 未评估 | 未评估 |
| B | 0,0.1,…,1.0 | 未评估 | 未评估 | 未评估 |

未构建任何 α 模型，因此 α=0/1 参数一致性和 MAE 复现门槛尚未验证，也未评估中间点。未推理，故尚无 clipped-moments.json。缺少22点的真实测量，未绘制 MAE–α 或 J/DFT–α 曲线。

与 SWA 的关系：已有 `experiments/swa-checkpoint-average-20261027-v1/static-progress.json` 记录 epoch1246 单点后处理验证 MAE 为2.8064154358110557e-5 eV，last3 平均为2.9051418433940542e-5 eV，last5 平均为4.430501977013936e-5 eV；其冻结 J/完整报告尚未完成。这些只是既有静态结果，本实验无法判断同轨迹插值是否与 SWA 结论一致。训练日志 Val-Loss 与上述后处理 H MAE 数值不同，后续端点复现不得混用。

作业30927因脚本初名 inspect.py 遮蔽 Python 标准库 inspect 而在导入阶段失败；脚本已更名 tree_check.py，作业30929成功。两次实际 Slurm 提交记录均按现有 submission-<job>.json 格式保存。sacct 返回“No space left on device”，故没有按队列消失推断完成，成功依据为显式检查收据。全部日志与失败记录保留。

所有已有 checkpoint 只读；未训练、微调或运行 DFT，未修改 methods/ 或既有实验目录。HANDOFF 只新增本实验索引。
