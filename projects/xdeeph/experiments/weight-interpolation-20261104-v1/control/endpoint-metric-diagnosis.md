结论：四个原始checkpoint与重建端点在同一评估脚本下逐结构、逐指标完全一致；四个日志Val-Loss均复现至相对差<0.01%。

本诊断全部在一个Slurm作业30953中执行，原始路径直接作为model_dir，未用重建副本代替，未触及任何中间点。原始checkpoint文件读取前后SHA256核验不变；各chunk的receipt记录直接读取来源。

1a比较400个验证结构的supervised_MAE、physical_MAE及原始前向native_MAE/元素数/dtype等逐值结果；全部字典逐值精确相等，不使用allclose或放宽容差。详见endpoint-original-exact-check.json。另逐一比较400个预测HDF5文件SHA256，全部相同，见endpoint-original-hdf5-hash-check.json。

|端点|结构数|原始路径正式H MAE/eV|重建端点正式H MAE/eV|逐值一致|
|---|---:|---:|---:|---|
|A-alpha-00|100|5.8569404051944071e-05|5.8569404051944071e-05|True|
|A-alpha-10|100|2.8064154358110557e-05|2.8064154358110557e-05|True|
|B-alpha-00|100|2.9734102546132867e-05|2.9734102546132867e-05|True|
|B-alpha-10|100|3.0564977698123783e-05|3.0564977698123783e-05|True|

1b使用安装包原生 `_build_eval_loss(LossConfig(loss_type="mae",spinful=True,standardize_gauge=False),symmetrize=False)`，无梯度或参数更新。原生监督loss的简单数值探针验证：按mask的有效复数矩阵元计算绝对误差均值；训练验证不采用推理写盘时的厄米化后处理。原训练日志和train.toml均为fp32，原始磁矩未截断；本诊断按训练输入保留fp32和原始磁矩，和正式评估的fp64/截断磁矩分开保存。正式评估协议没有改变。

四端点训练图路径与正式图经samefile核实为同一原始文件，证据见training-graph-path-check.json。验证子集为每份原dataset_split.json的validate，100个结构，集合及内容已核实一致；bs1、by_structure，沿用完整dataloader设置。训练日志记载padding及原生探针实测尺寸见下表。

调用原生Trainer._epoch_validate的控制探针：两个batch的有效元素数分别2和1、MAE分别1.5和10，损失追踪器得到5.75，证明日志先计算各batch有效元素MAE，再对batch等权平均；并非将所有batch元素合并加权（后者为13/3）。本实验bs1且四端点验证结构的有效元素数均一致，故这两种聚合在本数据上相同。探针仅运行验证函数，没有训练。

|端点|日志Val-Loss/eV|原生fp32重算/eV|相对差|<0.01%|batch padding (nodes,edges)|
|---|---:|---:|---:|---|---|
|A-712|6.426012e-05|6.42600977881e-05|-3.4565661e-07|True|[29], [1082]|
|A-1246|2.91645e-05|2.91669638864e-05|8.448238e-05|True|[29], [1082]|
|B-0|3.10478e-05|3.10491543314e-05|4.362085e-05|True|[29], [1082]|
|B-1|3.171846e-05|3.17182939762e-05|-5.2342972e-06|True|[29], [1082]|

之前原始前向fp64/截断输入与日志相差0.293%–0.757%，不能归因于checkpoint构建：同脚本对原始checkpoint和重建端点已完全相同。正式H MAE还使用厄米后处理，与未后处理的训练Val-Loss是不同指标。原生fp32复现是否成功逐端点列出；若仍有差异，不以放宽容差冒称已解释，CPU/GPU实现差异等未单独隔离的因素仍不能定量归因。

按用户授权，只以1a为继续条件。协议修正3已于2026-11-04 11:44:33+08:00在任何中间点评估之前写入并冻结，SHA256为`c72cc60be86cb808a9dc1c66cabf068b2281ffe0f4707cf33e393d39656455dd`；所有后续提交时间均晚于冻结时间，见revision3-submission-order-check.json；日志降为参考，正式端点参照是原始checkpoint经同一脚本得到的逐值结果。
