现在还不能判断，J13 能不能靠加长训练继续变准。两倍长训练和全部 checkpoint 的评估还没完成；这里先记录判读办法，完成后的汇总作业会写入曲线和结论。

固定原 NiBr2 G96 long seed42 的数据、split、模型、优化器和 batch_size=1，只把衰减步数从 202000 加到 404000。每 89 epoch 保存一次，约 1335 epoch，保留全部 15 个周期 checkpoint 和 best。

J13 明显更接近 1、最后仍在涨，支持此前训练不够；仍在原 long 水平且末段停住，支持模型或数据有限制。其余情况不硬下结论。DTR 单独报告，不用它判断 J。

图会同时按 epoch 和 epoch ÷ 实际总 epoch 对齐。旧 seed42 轨迹表中的 DTR 是 retained se-taylor-v1，不是本轮 wide；图上会注明，不直接比数值。seed43/44 的 wide 协议一致。

全部新产物在本实验目录。旧数据、配置、checkpoint 和 HANDOFF 只读，开始/结束 SHA256 记录在 control/preservation-check.json。

训练已提交：19000，a02 单 GPU。checkpoint 清单作业 19002，依赖 afterok:19000。五组 CPU 评估 19004/19006/19008/19010/19012，全部依赖 afterok:19000:19002，最多 9 个任务并行；汇总 19014 依赖这五组全部成功。

Pilot 通过：wide 180 个字段完全相同；mechanism 300 个结构 3000 项最大差值 2×10⁻¹⁵。原 long best 价带 J13 比值 0.72411149，Br/Ni onsite gap 为 0.00123329 / 0.03977421。共享盘预计新增约 12.16 GiB，低于 20 GiB。
