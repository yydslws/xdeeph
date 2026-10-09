训练和 validation 的 `sampler_type` 均为 `by_structure`；各自 batch_size 见表。历史模型为 CrI3 backbone sweep `batch-4`、epoch 293；正式模型为 `capacity-scan-gaussian-n160-long`、epoch 338。

MAE 为全部有效复数 Hamiltonian 元素误差模长的均值，保留原始 H 数值单位。历史模型固定输入 `[84_4,32_6,84_4,32_6]`，副本使用不同 `structure_id`，表内每个结构取两份 MAE 均值；采样器实际重排为 batch=1 逐份处理、batch=2 两份 32_6 后两份 84_4、batch=4 四份一起处理，因此 batch=2/4 的组成也不同。正式模型输入两份相同的 `84_4`。

| 模型 | 训练 / validation batch | 精度 | 推理 batch | 84_4 DFT MAE | 32_6 DFT MAE | 同 batch 双份输出 ΔMAE |
|---|---:|---|---:|---:|---:|---:|
| batch-4 | 4 / 4 | fp32 | 1 | 7.971125e-03 | 7.765459e-03 | — |
| batch-4 | 4 / 4 | fp32 | 2 | 3.430788e-03 | 3.342616e-03 | — |
| batch-4 | 4 / 4 | fp32 | 4 | 9.769718e-05 | 8.820012e-05 | — |
| batch-4 | 4 / 4 | fp64 | 1 | 7.971115e-03 | 7.765451e-03 | — |
| batch-4 | 4 / 4 | fp64 | 2 | 3.430779e-03 | 3.342608e-03 | — |
| batch-4 | 4 / 4 | fp64 | 4 | 9.770462e-05 | 8.820427e-05 | — |
| G160-long | 1 / 1 | fp32 | 2 | 6.416073e-03 | — | 2.584947e-08 |
| G160-long | 1 / 1 | fp64 | 2 | 6.416060e-03 | — | 4.522396e-17 |

正式模型双份输出只有舍入量级差异；该结构保留的单结构 fp32 推理 MAE，经本次 CPU 重算为 `4.942693e-05`。

前向边界核对：恢复边排序和各结构局部节点编号后，物理输入、标签及 mask 与源图一致，边未跨结构；同一结构在 fp64 batch=1/4 中的 984 条 hopping 边、l=0..5 Wigner 矩阵逐元素一致；写文件前预测与最终 HDF5 数值逐元素一致。

判断：模型前向计算依赖 batch 的大小/组成，较大的误差不是输出 ID 路由或 fp32 舍入造成的。

配置与日志：
- batch-4：[训练配置](/share/lws/projects/xdeeph/checkpoints/CrI3/batch-4/model/train.toml:64)、[训练与 validation 日志](/share/lws/projects/xdeeph/checkpoints/CrI3/batch-4/deepx.log:37)。
- capacity-scan-gaussian-n160-long：[训练配置](/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160-long/model/train.toml:64)、[训练与 validation 日志](/share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160-long/deepx.log:37)。

原始推理配置、日志、HDF5、写文件前的预测张量均保留在本目录；[逐份 MAE](/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/mae.csv)、[副本差异](/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/duplicate-comparison.csv)、[前向输入与输出核对](/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/forward-audit.json)、[完整分析](/share/lws/projects/xdeeph/experiments/batch-forward-check-20261009-v1/analysis.json)。

28 份新预测、8 个设置全部完成；原 checkpoint、配置、训练日志、split 等 70 个受保护文件的 SHA256 均未改变。没有训练、修改旧结果或更新 HANDOFF。
