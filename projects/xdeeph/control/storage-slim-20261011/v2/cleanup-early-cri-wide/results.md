已按用户本次明确授权删除最早那批 CrI3 wide 的原始推理输出：11,700 个文件，合计 227.411 GiB（244,180,778,400 字节）。

范围仅为 `/share/lws/projects/xdeeph/results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs/seed42|43|44/*/outputs/**/hamiltonian_pred.h5`。3 个 seed 各 20 个结构，每结构 195 个状态；每个 seed 删除 3,900 个文件、75.804 GiB。没有递归删目录，空目录保留。

60 个任务的完成回执、每任务 32 条方向统计、1,920 条汇总及各 seed 几何/算术 DTR 均已核验完整、非空且有限。原始 HDF5 状态与 manifest 逐项对应。用户明确删这整批原始输出，因此不额外生成 compact 或完整审计副本。

检查了运行/排队脚本的读入路径：它们复用原 pilot 的输入图、manifest 和统计 CSV，并在自己的本地 scratch 推理；不读取被删的旧 raw。模型、checkpoint、输入图、manifest、CSV/JSON、配置、日志、共享缓存均保留。579 个保留文件开始/结束 SHA256 相同；20 个输入图的大小、inode、mtime 相同。HANDOFF 没改；作业未暂停、取消或修改。

删除前完整清单为 deletion-manifest.csv，并已在第一次 unlink 前追加到 `control/cleanup/a-class-deletion-20261010.csv`。逐模型执行和空间日志为 execution.jsonl，执行总表为 execution-summary.json，依赖核查为 dependency-review.json。记录永久保留。

结束 `/share` 可用约 597.13 GiB；相比开始增加 227.24 GiB。共享盘还有并发写入，df 差值不等于本次删除的独占净增量。df 原始输出见 df-start.txt、df-end.txt。
