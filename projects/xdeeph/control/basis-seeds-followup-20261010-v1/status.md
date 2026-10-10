资源：gpu / deeph / normal；a01,a02,a03,a04,a09,a10通过检查；所有实际作业仅a10。初始5张空闲GPU；他人队列因PrivateData=jobs无法确认。

第1项：16训练17470–17485，long先提交；CrI3 wide17499及bootstrap17501依赖训练成功。约148.9 GPU小时（原日志估计，不含排队/编译）。

第2项：36个NiBr2 wide模型（12正式、4seed best、20定期checkpoint）；17497依赖17515 pilot。300训练结构的一阶敏感度17492；旧方法复现17523；32checkpoint机制推理17503/17505；汇总17507。所有推理N3 fp64、bs1、float64磁矩。

第3项：4份配置检查通过；当前无空闲GPU，17521在优先训练结束后检查a10余量并仅提交可容纳数量。时长见extra-training-plan.json。

第4项：6已有轨迹的MAE/DTR盘点及图已生成到独立目录。NiBr2的交换指标由上述机制批次补充；CrI3缺overlap S，不能确定三指标综合最佳。

旧结果和HANDOFF不修改；失败pilot记录保留在pilot-attempts.json。科学汇总由Slurm afterok链自动写入新目录；实际执行状态以status.json及Slurm为准。
