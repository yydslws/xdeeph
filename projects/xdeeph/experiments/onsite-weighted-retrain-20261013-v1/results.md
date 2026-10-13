加权best的J比值为 0.7738（配对95%区间 0.7462–0.8046）。Ni d对角onsite误差下降 10.7%，Br p完整onsite误差下降 5.0%。整体MAE为原long的 0.982 倍。

结果未达到加权有效的预定标准；改善有限，暂不做更强结论。

这里的best按加权验证loss选；所有物理指标均先除16。两倍长训练尚未完成或本轮汇总时没有最终结果，未画缺失值。

实际新增持久占用 6.2000 GiB；原件结束SHA256全部一致。

曲线：training-curves.png / training-curves.pdf；逐checkpoint：checkpoint-metrics.csv。



w=16。原 long best 的 Ni d 完整10×10绝对误差和为 359.72606990，Br 两套p完整12×12（含交叉块）为 384.23695784，全矩阵为 11276.28573414。两块分别占 3.190%、3.407%，合计 6.598%。

令 f 为两块占比，解 w f/(1-f+w f)=0.5，得到 w=(1-f)/f=14.1571。取简单的16，加权后占 53.056%。16能让complex64标签乘法精确，避免换dtype或产生超过1e-12的舍入误差。

pilot受监督mask口径：两块占 6.598%，理想w=14.1571，w=16后占 53.056%。pilot J比值=0.7241114918，目标0.72411149，一致=True。

500个结构全部变换并读回：所选标签乘16最大误差=0.0；其余标签及所有其他数组逐位相同。overlap、磁矩、mask、shape_mask、顺序不变。

配置除输入、输出、split路径和checkpoint保留设置外与原long逐项一致；split文件逐字节一致。fp32、seed42、batch1、Gaussian96、N3、diffusion_iterations2、优化器/学习率及202000衰减步数不变。每66epoch保存一次latest，10个周期checkpoint全留，另评best。best按加权验证loss选，不能当成物理单位MAE最优。

训练环境为deeph-xlafix，单GPU，独立JAX缓存上限8GiB。所有评估只用CPU：stats-only入口、fp64、float64磁矩、complex128、300训练结构、价带109–288、16k点、纯方向Huber，2000次配对bootstrap复用v2抽样。验证100结构MAE用不加权原单位；全矩阵MAE和子块MAE先除w。

归一化检查：原配置standardize_gauge=false；图元数据只有magmom_mean/std，没有H标签均值/方差；模板无H全局或按元素标签归一化选项。原model/variables.json只保存磁矩均值/标准差，未见H统计。内部实现加密，无法保证未公开的内部细节；新图标签统计保存在control/label-statistics.json，训练结束再核对variables.json。

CPU任务在节点本地登记空间，按实测峰值加50%（并保守预留8GiB缓存上限），不足每90秒重查；不设数组并发上限或ArrayTaskThrottle，不使用共享缓存。成功且统计验证后仅清除本任务新生节点临时推理；失败临时输出保留。

判读预先固定：J比值≥0.9且整体MAE≤原long的1.2倍算加权有效；J改善但整体MAE变差很多则报告取舍；Ni onsite误差明显下降但J不准则报告与一阶分析矛盾；Ni onsite误差没明显下降则说明单靠权重无效。

实际新增持久占用：6.2000 GiB（du -sB1）；不做提交前/share空间估算。

提交记录：`control/submission.json`；所有作业正常排队，不抢占、不更改19000及任何旧任务。HANDOFF、原图、原long checkpoint/配置开始SHA256已记录，结束会再次核验。站点强制创建/share/lws/slurm空调度日志，脚本应用日志重定向到本实验目录；无法通过脚本阻止站点日志创建。



```json

{
  "pilot": {
    "job_id": 20557,
    "node": "qdd10nb24a10g1",
    "CPU_only": true,
    "dependency": null,
    "reduction_job_id": 20560,
    "gate_job_id": 20561,
    "inference_job_status": "inference succeeded; reduction failed on shared ZIP handle",
    "reduction_retry": "independent ZIP reader per process, original new scratch reused",
    "J_ratio": 0.7241114917778041,
    "agrees": true,
    "gate_verified": true
  },
  "train": {
    "job_id": 20559,
    "node": "qdd10nb24a10g1",
    "gpu_count": 1,
    "dependency": null,
    "status": "RUNNING",
    "split_runtime_matches": true
  },
  "evaluation_status": "submitted with afterok; no array throttle or %N",
  "concurrency_cap": null,
  "old_jobs_modified": false,
  "plan": {
    "job_id": 20563,
    "dependency": "afterok:20559:20561",
    "array": null,
    "CPU_only": true,
    "node": "Slurm allocation, no fixed CPU node",
    "concurrency_cap": null,
    "slurm_requested_gpu": false,
    "status": "PENDING (Dependency)"
  },
  "evaluation": {
    "job_id": 20565,
    "dependency": "afterok:20563",
    "array": "0-10",
    "CPU_only": true,
    "node": "Slurm allocation, no fixed CPU node",
    "concurrency_cap": null,
    "slurm_requested_gpu": false,
    "status": "PENDING (Dependency)"
  },
  "baseline": {
    "job_id": 20567,
    "dependency": "afterok:20559:20561",
    "array": "0-26",
    "CPU_only": true,
    "node": "Slurm allocation, no fixed CPU node",
    "concurrency_cap": null,
    "slurm_requested_gpu": false,
    "status": "PENDING (Dependency)"
  },
  "summary": {
    "job_id": 20569,
    "dependency": "afterok:20565:20567",
    "array": null,
    "CPU_only": true,
    "node": "Slurm allocation, no fixed CPU node",
    "concurrency_cap": null,
    "slurm_requested_gpu": false,
    "status": "PENDING (Dependency)"
  },
  "predicted_weighted_checkpoints": 11,
  "all_periodic_and_best_retained": true
}

```
