# N3 fp64 全圈、批处理与 DTR 验证

执行用户指定的 A1 后续五项任务；完成分析即停止。无训练、无 checkpoint/split 改动，正式 se-taylor-v1、历史 A0/A1、S2/S3 原始结果及 HANDOFF 保留。A1 的 results.md 仅追加口径修正。

S3b 在本次检查时有 34 个推理作业：16403 已运行，不取消；16405–16469 共 33 个尚未运行的推理作业和依赖汇总 16471 已 `scontrol hold`。命令前后 Slurm 记录保存在 s3b-hold-receipt.json。没有删除文件。独立 S2-jitter 作业未改动；其依赖链包含已挂起的 S3 汇总，故本次另行运行已授权的全圈对照，不修改另一批的配置或输出。

S2 的三个已登记目标为 CrI3 G160 / 20_7、NiBr2 G96 / 256、NiBr2 G160 / 256，共三个模型/结构配对；复用其第一条大圆输入（0–355° 每5°，加360°闭合），每目标只推理一条曲线，四个 canonical 分区 full/onsite/hopping/near-target。S2 原 fp32 P 为 a/b 两次的均值，新 fp64 P 为单次曲线，不估计全圈真实推理噪声置信区间。辅助白噪声参考使用相同结构十个中心点的逐元素方差，条件于独立同方差圆对称复高斯假设。

五个模型各运行正式四结构 × 两方向 × 六有符号扰动，并各结构补充十个相同物理中心输入。保持原 fp32 输入序列化逐字节不变，只改变推理设置为 N3（float_type=fp64，JAX_ENABLE_X64=1，默认diffusion=2和target_symmetrize=true，by_structure/batch_size=1及既有XLA修补标志）。中心使用第一份预测计算新 R，而非十份均值，以匹配 A0 的中心噪声贡献；十份重复以高精度、先减去第一份的方法估计 σ²=ΣVar(H_entry,ddof=1)。使用原评分顺序和记录的有符号 absolute_step（NiBr2记录为实际几何弦长），复用原 taylor_residual、SVD投影和中心协方差公式 R_noise=σ√[tr(P)+1ᵀP1]。Monte Carlo 固定seed=20261008、10000次，复用协方差特征值和卡方等价实现。R_noise是RMS；MC均值另列。σ=0 时比值留空，不伪造无限显著性。

新表把历史 fp32 R/近似σ、历史 fp32 R/N0实测σ和新 fp64 R/新fp64实测σ并列，后者两个量来自同一批推理；不会用 fp64 σ 去除历史 fp32 R。原输入有限精度、有限步长截断、复杂协方差及采样范围仍限制物理解释。

批处理每模型只用两个不同的真实 validation 结构（CrI3:84_4/32_6，NiBr2:181/256），保留各自原始 structure_id 和 DFT 标签，在 fp32、batch_size=1/2 各一次。使用既有 decode_graph_labels / read_hdf5_blocks，正确转换图标签的 spin-row/spin-col/spatial-row/spatial-col 顺序到输出矩阵顺序，按有效mask计算全部边的复数模长 MAE；另存实/虚平均绝对误差，避免将独立分析MAE定义自动等同训练内部loss。输入均属于 retained validate split，训练配置及日志用于确认训练验证 sampler/batch_size。

N6审计核对的是实际输入 structure_id，不把物理source_id当作输出ID：其每设置十份物理重复使用十个不同路由ID。输出目录按实际ID匹配，输出键和输入边键对齐；因此没有实际重复ID覆盖证据。没有额外构造重复路由ID或追踪加密供应商采样器，不能推断未经测试的ID冲突行为，也不能仅凭图记录序号声称批成员或模型内部错位已定位。

所有配置、输入hash、checkpoint绑定、运行环境、job ID、实际x64和输出dtype见 manifest.json 及各模型 jobs/*/runtime.json；原始HDF5与逐元素σ均保留。初次合并遗漏静态轨道元数据的五个作业在启动阶段取消，输入/日志/脚本保留，修正图另存-v2，详情见 pre-inference-abort.json。新输入预检、200中心输入的正式不变量hash核验及28项现有噪声/评分测试通过。

入口：code/evaluation/fp64_noise_validation.py（prepare/submit/run）；CPU分析：code/evaluation/fp64_noise_validation_analysis.py。独立结果协议 fp64-noise-validation-v1，汇总 results/summaries/fp64-noise-validation/；未修改正式评分默认接口。
