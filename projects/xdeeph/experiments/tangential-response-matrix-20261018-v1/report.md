当前不能判断标量 J 是否掩盖其他磁响应误差：四结构 J 复现已通过，完整响应 pilot 正在运行。

局域转矩的模型/DFT 误差尚未完成，不能用运行中状态代替结果。

此为进度稿，最终统计完成后由control/aggregate.py替换；completion.json的done=false。

NiBr2 G96-long seed42与DFT四结构、八项J逐项复现，最大相对差2.5194e-14；J1+J3最大相对差2.8866e-15。CPU/fp64/bs=1，无训练、无DFT、无超参数搜索。pilot作业27730（NiBr2）、27731（CrI3）；全量未提交。

预注册见control/predeclared.md；离散度勘误见control/predeclared-clarification.md：按用户CrI3 36.96%锚定极差/|均值|，不是标准差/均值。CrI3 J1只报告绝对误差。

全部八个参考结构明显非共线，D、Γ、独立单离子各向异性不能唯一识别；将报告局域切向块、局域曲率、转矩和完整胞K。近邻逐周期像切向块及其谱已导出至periodic-bond-blocks-v1.csv。

约束 DFT 中真实转矩被约束场平衡，而数据里没有约束场。所以本实验只检验模型 H 是否复现 DFT H 的冻结场响应，不检验这些响应是否就是物理磁响应。

后续Slurm收尾作业27740依赖pilot完成，核查门槛后继续全量及最终report/completion/SHA256；当前交互控制器同样在监测，收尾作业优先采用已有提交以避免重复。状态以completion.json及逐任务completion.json为准。

已完成的pilot DFT检查：NiBr2三档差分与k=8→12均通过（K相对变化2.3332e-12）；CrI3三档差分通过，更密k仍在运行。尚未完成模型响应比较，不写误差结论。

用户后续要求取消pilot串行等待；已并行提交全部38项，其余2项pilot继续运行。最终报告仍须全部计算、数值检查及保护校验通过，当前尚未完成。执行顺序修订见control/parallel-execution-amendment.json。
