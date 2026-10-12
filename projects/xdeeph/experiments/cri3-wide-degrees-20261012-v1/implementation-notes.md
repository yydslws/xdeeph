角度生成器相对原wide.py只改步长和弦长公式，见angle-inputs.diff。适配层仍调用control/storage-slim-20261011/wide-slim.py的run与原Taylor/SNR函数。

旧协议pilot复制保留图到节点本地，保证输入数组逐bit相同；节点重生成旧输入时三角函数末位不同，失败发生在推理之前，记录见pilot-attempt-19480.json。新的角度输入在节点本地生成，每个磁矩数组保留SHA256，逐状态检查模长不变和实际角度误差≤1e-12度。

stats-only适配层只改存储生命周期：本地输入/模型副本/缓存/原始Hamiltonian，统计和回执在本实验目录。禁止空间不足时回退/share；成功后校验统计、SHA256并删除当前任务自己的临时目录。失败时仅留本地临时目录和失败回执，不复制原始输出到/share。

桥接选协议中前5个预定结构，4个模型seed42，1/2/5度三对输入维持原三次拟合定义；另重测旧协议用于逐角度残差贡献。曲线按窗口区分，5度的重叠可显示拟合窗口影响，不能把每个角度的两点当成独立三次拟合。

所有36个best checkpoint均与已有测量的params文件SHA256一致，见model-identity-check.json。bootstrap用旧数据验证，六basis的旧long/short值及区间精确复现，见bootstrap-old-reproduction.json。

用户后续授权切换到节点10 GPU。gpu-workflow.py继承原stats-only生命周期，继续通过wide-slim.py.run评分，只适配device/environment及原Task.infer中CPU专用断言。GPU版本仍N3 fp64、bs1、complex128，XLA设置复用项目deeph-xlafix配置。GPU与CPU以逐方向DTR/R/S、零点噪声与可靠性比较；输入数组必须完全相同；数值容差在gpu-pilot-comparison CSV中逐项记录。
