模块替换 DTR 预声明（评估开始前冻结）

以 epoch1246 params 为底座，每次仅一组改用 epoch89 对应叶子；所有模型 states 均为1246。0组/全部组端点 params 与原1246/89逐叶字节一致；states统一1246，原89 states是优化器状态，不要求等于1246。无训练、无DFT。

分组按实际参数树，互斥且穷尽，非按评估结果选择。nn_main_net下 embedding_norm=nn_so3_embed及node/edge_so3_layernorm；backbone_i=nn_so3_blocks[i]；magnetic_joint=nn_mag_tail的nn_joint_blocks、nn_nbr_weight及nn_exchange_tp_frozen；magnetic_onsite=nn_mag_tail.nn_onsite_mag；hamiltonian_heads=nn_mag_tail的lin_edge及lin_edge_prev。

|组|参数量|占比|
|---|---:|---:|
|embedding_norm|120024|0.7858014174%|
|backbone_0|3624705|23.7310731744%|
|backbone_1|3624705|23.7310731744%|
|backbone_2|3624705|23.7310731744%|
|magnetic_joint|2994279|19.6036516223%|
|magnetic_onsite|1217169|7.9688489421%|
|hamiltonian_heads|68501|0.4484784951%|

总参数量 15274088；逐叶归属见groups.json。

正面：DTR ≤ 0.80 × DTR(1246) 且完整验证 MAE ≤ 1.20 × MAE(1246)。至少一组正面则实验正面，否则负面；负面只记录数值，不分析原因、不追加实验。科学分组与阈值评估后不可修改。

MAE：完全复用weight-interpolation-radius-20261104-v1，bs1、原dataloader、fp64、磁矩clip，原100验证结构，厄米后处理后有效监督复数矩阵元绝对误差逐结构均值再平均。DTR：原double-long wide协议20结构×36方向，共720 residual算术均值，原fp64磁矩和±0.5/1/2倍步长；为精确复现使用原磁矩，按训练范围只读核验并记录clipped-moments.json，范围内不改。先重算两个端点及原始checkpoint端点DTR；与CSV及原方向行比较，技术复现容差1e-12绝对误差；通过后才评估单组模型。

空间：逐任务串行，原wide已测raw4.253GiB，单任务节点本地scratch限12GiB（含cache），持久输出预算6GiB，总峰值≤18GiB；原始推理输出仅在任务scratch产生，统计量核验后清理当前任务可重建输出，不保留大型raw审计副本。持久保存新params/states/config/log；仅清理本任务可重建scratch；旧输入、checkpoint、实验均只读，仅按用户要求追加HANDOFF索引。
