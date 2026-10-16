本轮已按出错即停要求终止，实际删除 **0 GiB、0 个文件**。输入图、缓存、模型副本均删除 0；全部 339,565 个候选文件仍在。清理目标未完成，本轮一次性授权到此失效。

原因：清理脚本把 squeue 返回的压缩数组编号 `23533_[400-499]` 直接传给 scontrol，收到 Invalid job id specified。错误发生在第一组删除前的依赖复查，尚未调用任何 unlink；没有重试或继续下一个实验。

候选文件的盘点元数据、硬链接、模型副本 SHA256、输入图生成依赖和分析报告预检均通过；149 行、124.35 GiB 的逐文件清单已写完。56,612 个保护文件的删除前 SHA256 基线已保存。没有删除发生，因此未执行删除后的全量 SHA256 比对，不声称保护文件已完成前后对比。

实验 | 实际释放 GiB | 删除文件数
---|---:|---:
`control/basis-seeds-followup-20261010-v1` | 0 | 0
`experiments/a1-noise-source` | 0 | 0
`experiments/bs1-test-remeasure-20261010` | 0 | 0
`experiments/fp64-mechanism-20261009` | 0 | 0
`experiments/smoothness-figure-20261013-v1` | 0 | 0
`results/CrI3/se-taylor-v1-fp64` | 0 | 0
`results/CrI3/se-taylor-v1-fp64-x64in` | 0 | 0
`results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | 0 | 0
`results/NiBr2/robust-implied-exchange-20261010-v1` | 0 | 0
`results/NiBr2/se-taylor-v1-fp64` | 0 | 0
`results/summaries/basis-seeds-followup-20261010-v1` | 0 | 0
`results/summaries/checkpoint-learning-20261010-v1` | 0 | 0
`tmp/resume-test-b1-20261009` | 0 | 0
`tmp/runtime-models` | 0 | 0

结束时 `/share` 可用 **3.253 TiB（3330.993 GiB）**。
重新统计 `/share/lws`：**1.075 TiB（1101.150 GiB）**，**1,935,310 个普通文件路径**；按 inode 去重 829.757 GiB。不跟随符号链接，不含目录元数据，包含本轮新增清理记录；其它作业正常写入。扫描错误数：0。

回收站 `/share/.trash`：4 KiB、0 个文件，未清空。登录节点 lsof +L1 未列出条目，但有 tracefs 无法 stat 警告，仅代表本节点可见范围。

跳过/未执行：预检逐文件跳过 0 个；因依赖复查程序错误，339,565 个文件全部未执行删除。审计清单列出的 10,568 个样本文件在删除前全部存在。

没有提交、暂停、取消、修改任何 Slurm 作业；没有更新 HANDOFF。CPU 检查全程使用 nice 19 / ionice idle。

永久记录：storage-deletion-20261016.csv；storage-deletion-20261016-log.csv（仅表头）；evidence/deleted-files.jsonl（空）；evidence/STOP-execute.json；evidence/protected-before.json；evidence/stopped-manifest-presence.json。

停止时队列出现 CrI3 exchange 的 band-2/3/4、fit-pilot 和 final-submit 作业。新数组作业的完整依赖复查未完成，因此没有据此执行删除；此前保护的 exchange / accuracy-paper 模型、图、split、代码、环境和正式来源均未删。
