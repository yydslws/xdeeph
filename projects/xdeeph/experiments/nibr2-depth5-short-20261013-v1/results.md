5 层还在训练或评估，Ni d 有没有改善还不能下结论。训练慢了多少也要等稳定 epoch 的记录；现在不提交长训练。

原 seed42 short 配置已核对，只改层数、输出位置和保存安排；图、split、G96、seed42、fp32、batch=1、Muon、学习率和 44,000 衰减步数都一致。参数量：15,274,088 → 22,523,498。每 16 epoch 保存，全部保留，另存 best。

`/share` 新增占用上界 18.69 GiB；原图用只读链接，不复制。评估原始输出只留节点本地临时盘，完成后只清理本任务生成的可重算文件。没有数组并发上限。

pilot：已通过，见 control/pilot-comparison.json。

|任务|作业号|依赖|节点要求|
|---|---|---|---|
|train|20929|无|qdd10nb24a03g1|
|pilot|20930|无|Slurm chooses; CPU only|
|pilot-gate-and-submit|20931|afterok:20930|CPU; Slurm chooses|
|plan|20947|afterok:20929:20931|Slurm chooses; CPU only|
|evaluation|20949|afterok:20947|Slurm chooses; CPU only|
|baselines|20951|afterok:20947|Slurm chooses; CPU only|
|summary|20953|afterok:20949:20951|Slurm chooses; CPU only|

判读先定：5 层 best 的 Ni d 贡献绝对值比三个 3 层种子都小、比三者平均至少小 30%，且 Ni d 能级斜率比三个都高，才建议做 5 层长训练。末周期是补充核对，J 只作参考。Ni d / Br p 贡献用对应 onsite 子块和 v2 的总误差 Huber 共同权重；同时附 v2 整块 onsite gap。5 层只有 seed42，不能据此说多种子稳定成立。

日志路径例外：初次训练和 pilot 提交受继承的 SBATCH_OUTPUT/ERROR 影响，Slurm 日志位于 /share/lws/slurm/；没有移动、删除或改动运行作业。后续提交显式指定本目录日志。其他新持久文件均位于本目录。
