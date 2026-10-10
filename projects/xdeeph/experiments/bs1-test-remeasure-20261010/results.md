已完成的 2 个 bs=4 训练模型，改用 bs=1 后 test MAE 是 bs=4 的 85.318–119.733 倍；其余直接可测模型尚未完成，13 个历史模型按用户要求跳过。

主表采用 pooled（所有有效复数 Hamiltonian 元素误差模长的均值），原始单位，不作单位换算。

| 模型 | 材料 | 训练 bs | test 结构数 | 日志 test MAE | 训练 bs 推理 MAE | bs=1 推理 MAE | bs=1 / 训练 bs | bs=1 / 日志 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch-4 | CrI3 | 4 | 196 | 8.921753e-05 | 8.9219142e-05 | 0.0076120433 | 85.3185 | 85.320041 |
| wide-batch-4 | CrI3 | 4 | 196 | 7.982262e-05 | 7.9870021e-05 | 0.0095630946 | 119.73322 | 119.80432 |
| wide-batch-4-long | CrI3 | 4 | 196 | 4.371546e-05 | 未完成 | 0.0084771208 | 未完成 | 193.91585 |
| wide-blocks-5-long | CrI3 | 1 | 196 | 4.63177e-05 | 4.6317653e-05 | 4.6317653e-05 | 1 | 0.99999899 |
| wide-lr-2p5e-4-long | NiBr2 | 1 | 100 | 3.217437e-05 | 3.2174248e-05 | 3.2174248e-05 | 1 | 0.99999622 |
| historical-batch-16-2026-09-21_08-09-05 | CrI3 | 16 | 196 | 0.0002583767 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-2-2026-09-20_12-42-07 | CrI3 | 2 | 196 | 9.576259e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-4-2026-09-20_12-42-07 | CrI3 | 4 | 196 | 9.203978e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-4-long-2026-09-21_15-11-10 | CrI3 | 4 | 196 | 5.437801e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-8-2026-09-21_08-08-37 | CrI3 | 8 | 196 | 0.0001229913 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40 | CrI3 | 4 | 196 | 5.326237e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17 | CrI3 | 4 | 196 | 4.9677e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-irreps-wide-batch-4-long-2026-09-23_14-12-23 | CrI3 | 4 | 196 | 5.147835e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-2-2026-09-20_20-55-25 | NiBr2 | 2 | 100 | 8.330697e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-2-long-2026-09-21_19-23-33 | NiBr2 | 2 | 100 | 5.98484e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-batch-4-2026-09-20_22-16-06 | NiBr2 | 4 | 100 | 8.49764e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17 | NiBr2 | 2 | 100 | 3.270132e-05 | 未完成 | 未完成 | 未完成 | 未完成 |
| historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17 | NiBr2 | 2 | 100 | 3.261558e-05 | 未完成 | 未完成 | 未完成 | 未完成 |

逐结构均值（先算每个结构的 MAE 再作算术平均）也保留在 summary.csv 中，完整逐结构结果为 per-structure.csv。两个材料内所有 test 结构的有效元素数相同，因此 pooled 和逐结构均值相同（仅浮点汇总末位差异）；本次校验不能从数值上区分两种汇总，后续以 pooled 为主。

校验：

| 模型 | 实测 pooled | 逐结构均值 | 日志 test MAE | 相对差异 |
| --- | --- | --- | --- | --- |
| wide-blocks-5-long | 4.6317653401e-05 | 4.6317653401e-05 | 4.6317700000e-05 | 0.000101% |
| wide-lr-2p5e-4-long | 3.2174248236e-05 | 3.2174248236e-05 | 3.2174370000e-05 | 0.000378% |

方法与核对：

- models.json 的非 bs=1 条目实际为 16 个，另加 2 个 bs=1 训练的校验 backbone。注册表与所有 checkpoint 的 train.toml 的 bs 一致。3 个正式非 bs=1 模型及两个校验有 control/runs JSON，bs 一致；13 个历史模型缺对应 control/runs JSON，无法完成三方核对，明确记在 inventory.json，未拿其他同名正式模型冒充。训练 bs 以各自 train.toml 为准。
- 每个模型使用 checkpoint 目录下 dataset_split.json 的原始 test 列表。CrI3 为 196 个，NiBr2 为 100 个；所有 ID 在各自训练图中找到。所有 best epoch 与 checkpoint_binding 和日志测试 epoch 一致。
- 图通过现有 merge_graph 生成，配置使用现有 config_text；使用 deeph-xlafix、fp32、by_structure、独立 JAX cache 和参考实验 XLA_FLAGS。NiBr2 历史配置缺 vr_focus_size 时，准备阶段在新目录内私有模型副本加现有兼容参数 256，源 checkpoint 不改；这些历史模型最终因 basis_rmax 缺失且用户要求不做兼容而跳过。
- by_structure 默认打乱顺序，复用 batch-dependence 的 get_indices 入口固定 test 顺序，每 N 个结构一批。实际 _predict 入口使用 global_batch 的非负结构 ID 排除 padding，同时核对每批索引、节点数、真实结构数、输入精度；失败检查直接拒绝作业。最后不足一批按实际数量运行并记录。
- MAE 复用 decode_graph_labels、read_hdf5_blocks，只算 shape_mask 与 mask 都有效的复数元素。HDF5 为 complex64；target_symmetrize=true，和参考实验一致。全部原始 Hamiltonian 输出保留。原始未写盘前预测的诊断值未作为本次 MAE。

失败和跳过：

用户后续明确要求不做历史兼容，只测能直接运行的模型。已停止兼容准备，没有提交兼容重跑作业；新目录内尚未完成的私有副本保留，不删除。

- 作业 17717：Slurm RaisedSignal:53 before script startup; no inference result。该尝试未用于 MAE。
- 作业 17716：Default sampler shuffled test indices; first index 85 instead of 0; rejected before model forward。该尝试未用于 MAE。
- 作业 17718：Default sampler shuffled test indices; first index 85 instead of 0; rejected before model forward。该尝试未用于 MAE。
- 作业 17758：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17759：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17760：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17761：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17762：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17763：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17764：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17765：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17766：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17767：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17768：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17769：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17770：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17771：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17772：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17773：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17774：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17775：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17776：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17777：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17778：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17779：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17780：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17781：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17782：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 作业 17783：旧 train.toml 缺少 basis_rmax，建模前失败，无预测；用户要求不做兼容，跳过该历史模型。。该尝试未用于 MAE。
- 两个校验的初版包装脚本遇到正常 SystemExit(0)，误记 success=false；原记录保留。通过完整前向返回记录、全部顺序批次、完整 HDF5 和 CLI 成功结束日志确认成功，另写 runtime-confirmed.json；后续脚本已修正。Slurm accounting 数据库不可用，完成证据采用上述实际运行记录。
- CrI3/wide-batch-4-long：not_run。
- CrI3/historical-batch-16-2026-09-21_08-09-05：skipped_incompatible。
- CrI3/historical-batch-2-2026-09-20_12-42-07：skipped_incompatible。
- CrI3/historical-batch-4-2026-09-20_12-42-07：skipped_incompatible。
- CrI3/historical-batch-4-long-2026-09-21_15-11-10：skipped_incompatible。
- CrI3/historical-batch-8-2026-09-21_08-08-37：skipped_incompatible。
- CrI3/historical-blocks-5-batch-4-long-resume-2026-09-22_19-44-40：skipped_incompatible。
- CrI3/historical-irreps-wide-add-l6-blocks-5-batch-4-long-2026-09-23_14-22-17：skipped_incompatible。
- CrI3/historical-irreps-wide-batch-4-long-2026-09-23_14-12-23：skipped_incompatible。
- NiBr2/historical-batch-2-2026-09-20_20-55-25：skipped_incompatible。
- NiBr2/historical-batch-2-long-2026-09-21_19-23-33：skipped_incompatible。
- NiBr2/historical-batch-4-2026-09-20_22-16-06：skipped_incompatible。
- NiBr2/historical-blocks-2-batch-2-lr-2p5e-4-long-2026-09-22_05-03-17：skipped_incompatible。
- NiBr2/historical-irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long-2026-09-23_14-22-17：skipped_incompatible。

数据保护：开始前与结束后对 646 个源 checkpoint 文件（含 params/states）、train.toml、dataset_split.json、deepx.log 作 SHA256，全部一致。明细为 sha256-before.json、sha256-after.json、sha256-verification.json。未提交训练、未修改 HANDOFF、未删除文件。
