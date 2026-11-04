结论：路径 A：待端点复现；路径 B：待端点复现。

仅NiBr2，α=0,0.1,…,1.0；不训练、不微调、不运行DFT或DTR。协议修正2已按用户授权放行checkpoint保存设置差异；日志/输出路径及seed差异列入白名单，其它训练配置相同，split内容完全相同。配置核验见control/config-whitelist-check.json。

路径A为同一double-long轨迹latest周期点epoch712→1246；路径B为seed42 best epoch661→seed43 best epoch658，均存在，且best与全程日志最小Val-Loss对应。

两路径均为原训练bs1/by_structure；推理复制原完整data.dataloader配置，未修改归一化。来源：

- A-712：`/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model/train.toml`。
- A-1246：`/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model/train.toml`。
- B-0：`/share/lws/projects/xdeeph/checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model/train.toml`。
- B-1：`/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43/outputs/2026-10-09_13-56-52/model/train.toml`。

所有插值点使用各自端点A的states（924叶优化器动量/计数，无前向归一化运行统计量）。params树729叶，路径、shape、dtype严格一致；StandardCheckpointer保存恢复逐叶字节哈希核实。原checkpoint文件构建前后SHA256不变，见control/source-sha256-*-build.json；α=0/1与原params完全一致证据见control/endpoint-build-check.json。

预声明SHA256：`c75239cfc1065f95705a8a2ee9ea210b8725e303f422683c7e65ab980b4c43d4`。native验证MAE与训练日志比较；主H MAE采用SWA厄米后处理有效监督复数元素口径，先逐结构再平均。两者不混用。复现容差rtol=0.001、atol=1e-9 eV，评估前冻结。


|路径|α|H MAE/μeV|平均训练带能量/eV|带能量J13/DFT|冻结J13/DFT|冻结J1/DFT|冻结J2/DFT|冻结J3/DFT|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A|0.0|待测|待测|待测|待测|待测|待测|待测|
|A|0.1|待测|待测|待测|待测|待测|待测|待测|
|A|0.2|待测|待测|待测|待测|待测|待测|待测|
|A|0.3|待测|待测|待测|待测|待测|待测|待测|
|A|0.4|待测|待测|待测|待测|待测|待测|待测|
|A|0.5|待测|待测|待测|待测|待测|待测|待测|
|A|0.6|待测|待测|待测|待测|待测|待测|待测|
|A|0.7|待测|待测|待测|待测|待测|待测|待测|
|A|0.8|待测|待测|待测|待测|待测|待测|待测|
|A|0.9|待测|待测|待测|待测|待测|待测|待测|
|A|1.0|待测|待测|待测|待测|待测|待测|待测|
|B|0.0|待测|待测|待测|待测|待测|待测|待测|
|B|0.1|待测|待测|待测|待测|待测|待测|待测|
|B|0.2|待测|待测|待测|待测|待测|待测|待测|
|B|0.3|待测|待测|待测|待测|待测|待测|待测|
|B|0.4|待测|待测|待测|待测|待测|待测|待测|
|B|0.5|待测|待测|待测|待测|待测|待测|待测|
|B|0.6|待测|待测|待测|待测|待测|待测|待测|
|B|0.7|待测|待测|待测|待测|待测|待测|待测|
|B|0.8|待测|待测|待测|待测|待测|待测|待测|
|B|0.9|待测|待测|待测|待测|待测|待测|待测|
|B|1.0|待测|待测|待测|待测|待测|待测|待测|

带能量按SWA原流程，对300训练结构计算12×12 k网格的第108:288条带占据本征值和的k均值，再报告结构均值，并拟合原band_J13/DFT。冻结J为原四参考结构模型J均值除以DFT J均值，保留SWA冻结场收敛检查，J13=J1+J3；主物理曲线为冻结J13，J1/J2/J3及带能量J13单独列出，不参与能垒判定。未完成的结构不参与四结构比值。

|路径/顶层模块|‖θ_A‖|‖θ_B‖|相对距离|余弦相似度|
|---|---:|---:|---:|---:|
|A/整体|904.5508569|937.3111752|0.2360373254|0.9737497453|
|A/['nn_main_net']|904.5508569|937.3111752|0.2360373254|0.9737497453|
|B/整体|700.3085794|686.3255365|1.390857494|0.0132547389|
|B/['nn_main_net']|700.3085794|686.3255365|1.390857494|0.0132547389|

两树只有一个顶层模块nn_main_net，故顶层分组与整体相同。距离和余弦本身不替代MAE能垒。

与SWA的关系：已有static-progress.json中epoch1246后处理MAE=28.06415436 μeV，last3平均=29.05141843 μeV、last5平均=44.30501977 μeV，完整冻结J结论尚未收口。本次尚无完整同轨迹曲线，不能判断与SWA的关系。

所有Slurm提交记录保存为control/submission-*.json。初次检查导入失败记录30927及成功30929均保留；此前停止版报告和预声明已归档，当前以协议修正2为准。
