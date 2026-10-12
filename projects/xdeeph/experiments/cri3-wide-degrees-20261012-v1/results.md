5–20 度重测尚未测完，科学结论待全量统计。

本轮已撤回本实验 GPU 作业 19574、19575、19576。完整回执已逐项核对；保留70个任务（69个主测、1个旧协议pilot桥接），所选结果CPU63个、GPU7个；已有其他完整副本和全部统计、回执均保留。

使用已验证的 workflow.run CPU入口，N3 fp64、bs1、float64磁矩、complex128输出、stats-only保持不变。节点本地生成和推理，统计成功后删除本任务临时原始输出。主测651个：19595；桥接39个：19601；自动汇总：19602。数组无%N或ArrayTaskThrottle；Slurm每任务预留64 CPU（推理OMP仍4），以128 CPU节点最多容纳两个16.90 GiB临时任务约束本地空间。/share整轮保留估算1.00 GiB。

GPU/CPU pilot已核对一致，可混合汇总。task-device-summary.csv记录每个任务的CPU/GPU来源，最终all-direction-residuals.csv和bridge-angle-directions.csv也加入device列；计算与bootstrap口径不变。审计和提交记录见control/。HANDOFF未更新。
