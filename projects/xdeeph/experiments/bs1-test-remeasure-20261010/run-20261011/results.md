测得有效结果的 3 个目标模型，bs=1 的 test MAE 是训练 bs 的 85.318–193.942 倍；其余 13 个历史模型因新版推理架构与 checkpoint 不兼容而实际运行失败，不能判断它们的 bs 效应。

主表采用 pooled（所有有效复数 Hamiltonian 元素误差模长的均值），原始单位，不作单位换算。

| 模型 | 材料 | 训练 bs | test 结构数 | 日志 test MAE | 训练 bs 推理 MAE | bs=1 推理 MAE | bs=1 / 训练 bs | bs=1 / 日志 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch-4 | CrI3 | 4 | 196 | 8.921753e-05 | 8.921923e-05 | 0.0076120433 | 85.318415 | 85.320041 |
| wide-batch-4 | CrI3 | 4 | 196 | 7.982262e-05 | 7.9870132e-05 | 0.0095630947 | 119.73305 | 119.80432 |
| wide-batch-4-long | CrI3 | 4 | 196 | 4.371546e-05 | 4.3709518e-05 | 0.0084771204 | 193.94221 | 193.91585 |
| wide-blocks-5-long | CrI3 | 1 | 196 | 4.63177e-05 | 4.6317682e-05 | 4.6317682e-05 | 1 | 0.99999961 |
| wide-lr-2p5e-4-long | NiBr2 | 1 | 100 | 3.217437e-05 | 3.2174198e-05 | 3.2174198e-05 | 1 | 0.99999466 |
| historical-batch-16-2026-09-21_08-09-05 | CrI3 | 16 | 196 | 0.0002583767 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-2-2026-09-20_12-42-07 | CrI3 | 2 | 196 | 9.576259e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-4-2026-09-20_12-42-07 | CrI3 | 4 | 196 | 9.203978e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-4-long-2026-09-21_15-11-10 | CrI3 | 4 | 196 | 5.437801e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-8-2026-09-21_08-08-37 | CrI3 | 8 | 196 | 0.0001229913 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40 | CrI3 | 4 | 196 | 5.326237e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17 | CrI3 | 4 | 196 | 4.9677e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-irreps-wide-batch-4-long-2026-09-23_14-12-23 | CrI3 | 4 | 196 | 5.147835e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-2-2026-09-20_20-55-25 | NiBr2 | 2 | 100 | 8.330697e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-2-long-2026-09-21_19-23-33 | NiBr2 | 2 | 100 | 5.98484e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-batch-4-2026-09-20_22-16-06 | NiBr2 | 4 | 100 | 8.49764e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17 | NiBr2 | 2 | 100 | 3.270132e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |
| historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17 | NiBr2 | 2 | 100 | 3.261558e-05 | 推理失败 | 推理失败 | 推理失败 | 推理失败 |

逐结构均值（先算每个结构的 MAE 再作算术平均）也保留在 summary.csv 中，完整逐结构结果为 per-structure.csv。两个材料内所有 test 结构的有效元素数相同，因此 pooled 和逐结构均值相同（仅浮点汇总末位差异）；本次校验不能从数值上区分两种汇总，后续以 pooled 为主。

校验：

| 模型 | 实测 pooled | 逐结构均值 | 日志 test MAE | 相对差异 |
| --- | --- | --- | --- | --- |
| wide-blocks-5-long | 4.6317682162e-05 | 4.6317682162e-05 | 4.6317700000e-05 | 0.000039% |
| wide-lr-2p5e-4-long | 3.2174198151e-05 | 3.2174198151e-05 | 3.2174370000e-05 | 0.000534% |

方法与核对：

- models.json 的非 bs=1 条目实际为 16 个，另加 2 个 bs=1 训练的校验 backbone。注册表与所有 checkpoint 的 train.toml 的 bs 一致。3 个正式非 bs=1 模型及两个校验有 control/runs JSON，bs 一致；13 个历史模型缺对应 control/runs JSON，无法完成三方核对，明确记在 inventory.json，未拿其他同名正式模型冒充。训练 bs 以各自 train.toml 为准。
- 每个模型使用 checkpoint 目录下 dataset_split.json 的原始 test 列表。CrI3 为 196 个，NiBr2 为 100 个；所有 ID 在各自训练图中找到。所有 best epoch 与 checkpoint_binding 和日志测试 epoch 一致。
- 图复用原实验由 merge_graph 生成的 test 图；本次逐项比对源图的标签、掩码、边键、原子和磁矩数组，全部相同（input-audit.json），配置使用现有 config_text；使用 deeph-xlafix、fp32、by_structure、独立 JAX cache 和参考实验 XLA_FLAGS。历史配置在本次私有副本内把 gaussian_basis_rmax 映射为 basis_rmax，使用 Gaussian 默认 basis_num=0（128）；缺 vr_focus_size 的 NiBr2 配置补兼容值 256。源 checkpoint 不改，副本参数逐文件 hash 相同，完整映射见 inventory.json。
- by_structure 默认打乱顺序，复用 batch-dependence 的 get_indices 入口固定 test 顺序，每 N 个结构一批。实际 _predict 入口使用 global_batch 的非负结构 ID 排除 padding，同时核对每批索引、节点数、真实结构数、输入精度；失败检查直接拒绝作业。最后不足一批按实际数量运行并记录。
- MAE 复用 decode_graph_labels、read_hdf5_blocks，只算 shape_mask 与 mask 都有效的复数元素。HDF5 为 complex64；target_symmetrize=true，和参考实验一致。全部原始 Hamiltonian 输出保留。原始未写盘前预测的诊断值未作为本次 MAE。

失败和跳过：

- 作业 18120：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18121：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18122：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18123：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18124：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18125：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18129：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18130：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18131：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18132：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18133：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18134：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18135：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18136：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18144：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18145：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18146：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- 作业 18147：qdd10nb24a01g1 在脚本启动前 RaisedSignal:53，无推理输出；新提交避开该节点。该尝试未用于 MAE。
- CrI3/historical-batch-16-2026-09-21_08-09-05：failed_incompatible。
- CrI3/historical-batch-2-2026-09-20_12-42-07：failed_incompatible。
- CrI3/historical-batch-4-2026-09-20_12-42-07：failed_incompatible。
- CrI3/historical-batch-4-long-2026-09-21_15-11-10：failed_incompatible。
- CrI3/historical-batch-8-2026-09-21_08-08-37：failed_incompatible。
- CrI3/historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40：failed_incompatible。
- CrI3/historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17：failed_incompatible。
- CrI3/historical-irreps-wide-batch-4-long-2026-09-23_14-12-23：failed_incompatible。
- NiBr2/historical-batch-2-2026-09-20_20-55-25：failed_incompatible。
- NiBr2/historical-batch-2-long-2026-09-21_19-23-33：failed_incompatible。
- NiBr2/historical-batch-4-2026-09-20_22-16-06：failed_incompatible。
- NiBr2/historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17：failed_incompatible。
- NiBr2/historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17：failed_incompatible。
- 所有历史模型的两种 bs 均实际尝试。配置字段补齐后，恢复检查发现旧磁性模块参数树与新版 nn_joint_blocks 不一致（例如 7811083 对 7811305）。仅改配置不能恢复原模型，未绕过检查、未改参数。详见 historical-architecture-audit.json 和各作业 inference.log；这些失败没有任何 MAE，也没有混入正式结果。

数据保护：开始前与结束后对 649 个源 checkpoint 文件（含 params/states）、train.toml、dataset_split.json、deepx.log 作 SHA256，全部一致。明细为 sha256-before.json、sha256-after.json、sha256-verification.json。未提交训练、未修改 HANDOFF、未删除文件。

历史失败作业的实际提交 ID、错误、0 次前向调用和 0 个 Hamiltonian 输出详见 failed-inference-jobs.json。需与历史磁性模块匹配的推理实现才能补齐，当前 deeph-xlafix 不能直接加载这 13 个 checkpoint。

本次所有新文件保存于 run-20261011 子目录；已有父目录文件不改。开始前与结束后 SHA256 还覆盖 HANDOFF、AGENTS 和模型注册表。

补充核对：历史训练日志和当前环境都标称 DeepH 1.3.2，但参数树显示实现有变化；不能仅凭版本号判断兼容。两套现有完整环境均为当前 1.3.2，未发现可直接恢复旧磁性模块的已有环境。版本证据为 historical-training-versions.json、available-runtime-versions.json。
