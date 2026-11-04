第 1 关：执行中；第 2 关：未执行。

科学判据：control/predeclared.md。人造在位平移不等于真实 DFT+U，本实验只检验方法机制。

基准：NiBr2 double-long epoch1246；原调度峰值 lr_peak=0.00025；拟合门槛为2×28.0641544=56.1283088 μeV；半径门槛严格小于4.04%。推理沿用冻结fp64、bs1/by_structure、原完整dataloader、moment_clip、厄米后处理有效监督复数矩阵元逐结构MAE。

|标签|学习率档位|学习率|保存点epoch|标签验证H MAE / μeV|拟合|相对范数|权重余弦|
|---|---|---:|---:|---:|---|---:|---:|
|N|0.01×lr_peak|2.5e-06|10|28.0029511547|是|0.00058736840843|0.999999827573|

整体及逐顶层模块范数与余弦见 control/distances/；优化器计数见 control/optimizer-checks/；标签逐结构校验见 control/label-check-*.json；逐结构指标与 clipped-moments.json 见 metrics/；Slurm 提交记录见 control/submission-*.json。

## 技术备注

项目自有对象元数据采用 allow_pickle=True；人工标签以complex128保存指定平移的fp64加法值，重新读盘逐值核实，训练保持fp32。兼容配置仅在本实验副本补vr_focus_size=256并设置人工标签路径，原始文件只读；从上一实验只读复制已有编译缓存到本实验目录，未改写共享或旧缓存。

首个训练作业超过一小时未输出epoch且GPU持续空闲，保留全部产物后以相同科学配置重启，CPU从4增至16逻辑核，使用父进程采样器观察调用栈；未改标签、学习率、dataloader或任何科学判据。
