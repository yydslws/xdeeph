# 结论

**前置检查未通过，已按要求停止。没有运行螺旋推理或能带求解，没有提交正式任务，因此本次复现未完成，不能报告四模型带隙、四模型能带差异或对论文DFT的误差。**

NiBr2-B20-short 的114原子FM与3×3 FM几何边相对差为 1.504741392599e-10，超过预设阈值1e-10。未放宽阈值、未自行修正或重跑。其余两模型未继续检查。该失败仅说明没有通过本次严格数值一致性门槛，不能据此推断能带的物理误差。

论文源数据下载成功，含Extended Fig. 1b的DFT与xDeepH能带数字。论文DFT带隙为1.291052 eV；可计算论文自身xDeepH对DFT的基线，见下表。

平均绝对误差（MAE）是配对能量差绝对值的算术平均，最大误差是这些绝对差的最大值；乘1000换算为meV。以DFT点为公共网格，按Γ–X–S–Y–Γ的每段端点对齐并线性插值，以离带隙的顺序配对价带和导带（每k点最高价带为1216、最低导带为1217）。只计对照DFT中落在论文两段显示窗口±[0.6,1.0]eV的能量点。插值误差包含在此基线中。

|模型对论文DFT|零点处理|MAE (meV)|最大误差 (meV)|配对样本数|
|---|---|---:|---:|---:|
|论文xDeepH|midgap|5.434985|23.576667|22209|
|论文xDeepH|paper_source_zero|5.310098|22.576667|22381|
|NiBr2-G160-short|未计算|—|—|—|
|NiBr2-B20-short|未计算|—|—|—|
|NiBr2-G160-long|未计算|—|—|—|
|NiBr2-B16-long|未计算|—|—|—|

midgap：DFT与论文xDeepH分别减去各自带隙中点后比较。paper_source_zero：保留工作簿中的原始零点再比较，相应显示窗口也按该零点裁剪，所以两行样本数略有差异。工作簿没有解释零点的来源，不能断言其是严格带隙中点或费米能。

## 论文源数据

- 下载网址：https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM3_ESM.xlsx
- 登录节点：qdd10nbj06c04；未在计算节点联网下载。
- 文件：paper-source-data/43588_2023_424_MOESM3_ESM.xlsx；大小24640750 bytes。
- SHA256：`646e17d13f21019cb1561424e71e4a332976edc9d95d981eb573bbe2f8b84dfe`。

工作簿有六张工作表：Extended Fig 1b (DFT)、Extended Fig 1b (xDeepH)，以及Extended Fig 1d左右图各自的DFT/xDeepH。该MOESM3文件未包含Extended Fig 2表。

|工作表|带数|k点数|
|---|---:|---:|
|Extended Fig 1b (DFT)|3952|240|
|Extended Fig 1b (xDeepH)|3952|100|
|Extended Fig 1d (left; DFT)|9088|60|
|Extended Fig 1d (left; xDeepH)|9088|60|
|Extended Fig 1d (right; DFT)|9088|60|
|Extended Fig 1d (right; xDeepH)|9088|60|

A列是从1起的带号，后续各列是k点，单元格为能量。横轴表头明确是k-point index，未给物理长度单位；能量没有独立单位标签，与论文能量尺度一致按eV处理。

Fig 1b DFT的高对称点编号为1/60/120/180/240，论文xDeepH为1/10/50/60/100，因此不能直接逐列相减。每段分别线性映射到相同端点再对齐，避免不同k点数与分段比例造成错配。

带隙由整条路径最低导带的最小值减去最高价带的最大值；带隙中点为这两个极值的平均。DFT：VBM=−0.650526、CBM=0.640526、中点=−0.005000 eV，带隙1.291052 eV。论文xDeepH：VBM=−0.652937、CBM=0.644937、中点=−0.004000 eV，带隙1.297874 eV。两组数据都包含3952条排序能带。

## 前置检查与结构

相对差定义为：将114原子胞的每条几何边与3×3原图中对应边配对，拼接全部复数Hamiltonian矩阵元，以差值的Frobenius范数除以3×3参考矩阵元的Frobenius范数。两胞均为沿a的面内FM，Ni磁矩1.3833400011062622 μB、Br为0；使用fp64、CPU、batch_size=1及原runner的超胞校正，Qpad_ref直接复用每模型16验证结构的平均。

|模型|相对差|阈值|结论|
|---|---:|---:|---|
|NiBr2-G160-short|5.613492082073e-12|1e-10|通过|
|NiBr2-B20-short|1.504741392599e-10|1e-10|失败，停止|
|NiBr2-G160-long|未检查|1e-10|未继续|
|NiBr2-B16-long|未检查|1e-10|未继续|

模型来源、epoch与split完整记录于control/models.json，与supercell-size-test-20261015-v1一致。

几何预检查通过：采用行向量超胞矩阵[[19,0,0],[1,2,0],[0,0,1]]，行列式38，114原子、38 Ni、4446条边。边按7.5Å枚举再由原3×3 DFT边集合过滤，S由同一几何映射复制；边位移最大映射偏差约9.13e-14Å。

继承原图微小几何偏差，胞内夹角约90.0001605°；未理想化原晶格，以避免改变几何边与原图的一致性。磁矩构造代码采用层内正交a/y轴与θ=180°−360°x/(19a)，但由于门槛失败，螺旋构造未用于推理。计划路径为Γ–X–S–Y–Γ，共205点，各段按倒易长度分配9/93/9/93个间隔；占据1216带。上述路径没有实际执行本征求解。论文3×15×1是其DFT自洽网格，本次没有执行DFT。

## 资源、存储与保护

试点作业22895，节点qdd10nb24a09g1，8核、32GiB、4小时。Slurm ReqTRES/AllocTRES仅CPU/内存/节点，没有GPU；CUDA_VISIBLE_DEVICES为空，推理收据确认cpu:0与x64。排除qdd10nb24a01g1，未训练，未修改其他作业。

实测运行耗时436.930秒（7.282分钟）；进程树峰值RSS=6751703040 bytes（6.288GiB）；节点本地scratch峰值=317532203 bytes（302.822MiB）。0.5秒轮询并在步骤结束时补采样；这些只覆盖FM检查，不能据此估计完整螺旋能带任务的正式资源。Slurm accounting数据库连接失败，sacct统计未取得。

使用smoothness-hopping-bands同一修复版Reservation：按文件锁协调本地空间，检查真正节点本地文件系统，空间不足等待。试点初始预约36GiB；因提前停止，尚无完整实测×1.5的正式资源申请。

只删除本任务新生成的节点本地scratch，已清理完毕；没有保留原始Hamiltonian审计样本（0个，未达到螺旋生产阶段）。没有删除或改写旧实验、模型checkpoint、split、原图或HANDOFF。所有最终文件均在本实验目录。Slurm继承环境曾覆盖日志目的地，本任务两个日志已移回本目录，未移动其他文件。

开始前估计/share新增1GiB，小于20GiB，未使用--confirm-over-20gib；实际存储量见completion.json。/share结束时可用约3.3TiB，精确字节数见control/share-space-after.txt。

输入保护SHA256前后完全一致：145个文件，变动0。包括使用的params/states、配置、split、图文件、下载论文工作簿，以及两个指定旧实验中读到的文件。清单见control/sha256-before.json与sha256-after.json。

交付状态：report.md、completion.json、checks.json、paper-baseline.csv、论文原始工作簿、解析数据和收据已提供；bands.csv、summary.csv、四模型图及叠图未生成，因为用户指定前置检查失败必须停止。
