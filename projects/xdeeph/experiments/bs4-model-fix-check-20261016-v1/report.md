结论：检查尚未完成，目前不能判断修正后能否单独用。

本实验仅 CPU、fp64、无训练。所有推理及数值分析在 Slurm 中执行，排除 qdd10nb24a01g1。

开跑前判读规则：c1 或 c2 的 test 结构平均 MAE 与 a 相差 <5%，认定“修好了，可以单独用”。另比较误差变化及预测相对差与 a/a2 自然分组波动；如不超过自然波动，则标为自然波动以内。两种修正按接近 a 的实际程度报告。任一第 1 步检查失败，停止后续计算并如实报告。

全部 MAE 按正式厄米后处理后的 H，与图中 DFT 标签在有效监督元素上取绝对差平均，乘 10^6 得 μeV；先逐结构平均再平均为结构平均，按有效元素数加权为元素合并平均。onsite 指平移向量为零且两原子相同的块，其余为 hopping。预测相对差为 ||H方法−Ha||F/||Ha||F，同一有效元素口径。校准相对波动记录标准差/均值及(最大−最小)/均值。

/share 新增空间预算 256 MiB，小于 20 GiB；不保留全量原始 H。

训练与旧测试 dataloader 差异（正式分组采用训练设置）：
- batch-4：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}
- wide-batch-4：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}
- wide-batch-4-long：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}
