更新时间：2026-10-10T15:47:28.857570+08:00

资源：gpu / deeph / normal；a01,a02,a03,a04,a09,a10通过单GPU提交检查。所有实际作业固定a10。初始5张空闲GPU；他人排队因PrivateData=jobs无法确认。

第1项：16训练17470–17485，long先提交；新seed wide17499，层级bootstrap/组内比较17501依赖训练成功。

第2项：NiBr2 wide已完成18/720个结构任务；机制已完成1/32个checkpoint。pilot和旧方法复现均通过。其余wide17497、机制17505正在运行，汇总17507在成功后生成两条seed轨迹图、各自Spearman及综合checkpoint选择。

第3项：4份配置检查通过；GPU估计分别32.5/20.8/16.1/16.1小时，计划预留40.0/26.0/20.3/20.3小时。资源门17521在第1项完成后仅按a10空闲GPU数量提交，不迁移。

第4项：6条已有完整MAE/DTR轨迹图表、12条seed轨迹的132个checkpoint和3258个validation MAE点已盘点。三指标选择待新NiBr2测量；CrI3无overlap S，不能计算同一定义的价带交换比值。未测指标明确留空。

旧结果与HANDOFF hash检查通过。共享训练缓存的实际路径为code/CrI3/.jax_jit_cache。

[已有轨迹盘点](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/existing-trajectory-inventory/results.md)

[实验及方法定义](/share/lws/projects/xdeeph/experiments/basis-seeds-followup-20261010-v1/PLAN.md)
