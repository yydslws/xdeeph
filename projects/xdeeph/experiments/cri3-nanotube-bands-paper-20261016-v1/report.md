**结论：四模型、两种磁结构的 Γ–Z 能带及论文 DFT 数字对照已完成。**

论文数字对照先列如下。每个 k 点把价带按离带隙由近到远排序，导带同样排序，逐序配对。横轴使用论文相同的 60 个 Γ–Z 点（轴向倒格矢分量 0 到 1/2），无需插值。零点分别取全路径 VBM 与 CBM 的平均，只选择 DFT 能量位于图示 [−0.9,−0.35] 或 [0.35,0.85] eV 窗口内的配对点。MAE 是配对绝对差的算术平均，最大误差取最大绝对差，均换算为 meV。

| 模型 | 磁结构 | 零点 | MAE (meV) | 最大误差 (meV) |
|---|---|---|---:|---:|
| paper-xDeepH | radial | raw | 3.079695 | 9.988000 |
| paper-xDeepH | radial | aligned | 3.079695 | 9.988000 |
| paper-xDeepH | fm | raw | 1.465391 | 7.065000 |
| paper-xDeepH | fm | aligned | 2.800964 | 9.065000 |
| CrI3-G160-short-seed42 | radial | aligned | 6.604882 | 14.273239 |
| CrI3-G160-short-seed42 | fm | aligned | 6.668093 | 14.560842 |
| CrI3-B16-short-seed42 | radial | aligned | 7.263848 | 15.322852 |
| CrI3-B16-short-seed42 | fm | aligned | 6.948678 | 16.100620 |
| CrI3-G160-long-seed42 | radial | aligned | 5.002126 | 13.884595 |
| CrI3-G160-long-seed42 | fm | aligned | 4.493086 | 14.887294 |
| CrI3-B16-long-seed42 | radial | aligned | 4.498300 | 11.105137 |
| CrI3-B16-long-seed42 | fm | aligned | 4.240169 | 11.528041 |

论文源数据已取得，并非只有图片对照。源文件：https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM3_ESM.xlsx；大小 24640750 字节；SHA256 `646e17d13f21019cb1561424e71e4a332976edc9d95d981eb573bbe2f8b84dfe`。
工作簿六个表分别为扩展图 1b 的 DFT/xDeepH，以及扩展图 1d 的 left/right × DFT/xDeepH；没有扩展图 2 工作表。行是能带编号，列是 k 点编号，1d 每表 9088 条带、60 个点，端点明确标为 Gamma 和 Z，没有注明物理长度单位。能量按与论文一致的 eV 读取。工作簿没有独立的零点说明；DFT 两组和径向 xDeepH 的带隙中点为 0，铁磁 xDeepH 为 −0.002 eV，因此表中保留源数据原零点（raw）和各自带隙中点（aligned）两种论文基准。论文 DFT 径向/铁磁带隙为 0.824122/0.804046 eV，相差 20.076 meV。

带隙定义为全路径最低未占据带能量 CBM 减最高占据带能量 VBM。占据带数由 VPS 价电子数决定：Cr 14、I 7，纳米管为 64×14+192×7=2240。summary.csv 的 VBM/CBM 是未平移的预测能量，bands.csv 是相对各自带隙中点的能量，仅保存 [−1.2,1.2] eV。

| 模型 | 磁结构 | 带隙 (eV) | VBM k 序号 | CBM k 序号 |
|---|---|---:|---:|---:|
| CrI3-G160-short-seed42 | radial | 0.83913013 | 0 | 0 |
| CrI3-G160-short-seed42 | fm | 0.81956691 | 0 | 51 |
| CrI3-B16-short-seed42 | radial | 0.84093444 | 0 | 0 |
| CrI3-B16-short-seed42 | fm | 0.82175625 | 0 | 51 |
| CrI3-G160-long-seed42 | radial | 0.83458470 | 0 | 0 |
| CrI3-G160-long-seed42 | fm | 0.81708316 | 0 | 51 |
| CrI3-B16-long-seed42 | radial | 0.83313672 | 0 | 0 |
| CrI3-B16-long-seed42 | fm | 0.81405373 | 0 | 51 |
CrI3-G160-short-seed42 径向−铁磁的带隙差：19.563219 meV。
CrI3-B16-short-seed42 径向−铁磁的带隙差：19.178191 meV。
CrI3-G160-long-seed42 径向−铁磁的带隙差：17.501543 meV。
CrI3-B16-long-seed42 径向−铁磁的带隙差：19.082984 meV。

模型间差异按相同磁结构、相同 k 点、相同全局带号配对；两组都位于 [−1.2,1.2] eV 时纳入，能量均先按各自带隙中点对齐。下表为所有配对绝对差的平均与最大值，不混入深层芯态。完整数字见 model-pair-differences.csv。

| 模型 A | 模型 B | 磁结构 | 平均差 (meV) | 最大差 (meV) |
|---|---|---|---:|---:|
| CrI3-G160-short-seed42 | CrI3-B16-short-seed42 | radial | 2.139563 | 14.007244 |
| CrI3-G160-short-seed42 | CrI3-G160-long-seed42 | radial | 2.424418 | 15.028468 |
| CrI3-G160-short-seed42 | CrI3-B16-long-seed42 | radial | 2.713416 | 12.291346 |
| CrI3-B16-short-seed42 | CrI3-G160-long-seed42 | radial | 3.184107 | 14.663758 |
| CrI3-B16-short-seed42 | CrI3-B16-long-seed42 | radial | 3.220964 | 9.452398 |
| CrI3-G160-long-seed42 | CrI3-B16-long-seed42 | radial | 1.208702 | 5.552047 |
| CrI3-G160-short-seed42 | CrI3-B16-short-seed42 | fm | 1.856891 | 12.980100 |
| CrI3-G160-short-seed42 | CrI3-G160-long-seed42 | fm | 2.457657 | 12.197919 |
| CrI3-G160-short-seed42 | CrI3-B16-long-seed42 | fm | 2.682041 | 9.495978 |
| CrI3-B16-short-seed42 | CrI3-G160-long-seed42 | fm | 2.861791 | 11.905718 |
| CrI3-B16-short-seed42 | CrI3-B16-long-seed42 | fm | 2.999464 | 9.177090 |
| CrI3-G160-long-seed42 | CrI3-B16-long-seed42 | fm | 1.243024 | 5.030788 |

OpenMX 验证：NiBr2 S 的 1053 块与图边集合完全一致，纯轨道置换后逐元最大差 4.78131729764e-08（门槛 1e−6），公开首键前三个数最大差 4.87378175402e-14。CrI3 100_1 的 1016 块完全一致。S 正定性用最小本征值检查；四个 k 点详情如下。没有拟合符号、相位或单位倍率。

| k（分数坐标） | S 最小本征值 | 费米能下占据数 | 带隙 (eV) |
|---|---:|---:|---:|
| [0.0, 0.0, 0.0] | 0.004388579042 | 280 | 0.7210862981 |
| [0.137, 0.219, 0.071] | 0.004884446986 | 280 | 0.8781792664 |
| [0.311, 0.083, 0.193] | 0.005071657443 | 280 | 0.9054658452 |
| [0.417, 0.271, 0.127] | 0.005573618778 | 280 | 0.9334752901 |

公开费米能 −4.945187453164567 eV 在以上四点均位于带隙内，32 原子胞占据数均为 280，与 8×14+24×7 相符。S、轨道顺序和价电子计数因此通过样本验收。

CrI3-G160-short-seed42 的 I 磁矩与超胞检查：`{"iodine_moment_max_H_difference_eV": 0.0, "supercell_relative_H_difference": 1.134970388683781e-15, "supercell_max_abs_H_difference_eV": 5.329070535259437e-14, "reference_nononsite_edges": 984.0, "calibration_structures": 16, "plane32_edges": 1016, "plane128_edges": 4064, "passed": true, "error": null}`。
CrI3-B16-short-seed42 的 I 磁矩与超胞检查：`{"iodine_moment_max_H_difference_eV": 0.0, "supercell_relative_H_difference": 1.2279713392525212e-15, "supercell_max_abs_H_difference_eV": 4.973799159168569e-14, "reference_nononsite_edges": 984.0, "calibration_structures": 16, "plane32_edges": 1016, "plane128_edges": 4064, "passed": true, "error": null}`。
CrI3-G160-long-seed42 的 I 磁矩与超胞检查：`{"iodine_moment_max_H_difference_eV": 0.0, "supercell_relative_H_difference": 1.1189288679969865e-15, "supercell_max_abs_H_difference_eV": 5.329070521264413e-14, "reference_nononsite_edges": 984.0, "calibration_structures": 16, "plane32_edges": 1016, "plane128_edges": 4064, "passed": true, "error": null}`。
CrI3-B16-long-seed42 的 I 磁矩与超胞检查：`{"iodine_moment_max_H_difference_eV": 0.0, "supercell_relative_H_difference": 1.167300044974693e-15, "supercell_max_abs_H_difference_eV": 4.973799166501833e-14, "reference_nononsite_edges": 984.0, "calibration_structures": 16, "plane32_edges": 1016, "plane128_edges": 4064, "passed": true, "error": null}`。

结构：100 套几何晶格相同、原子顺序相同；先逐原子平均，再将 32 原子 2×2 胞的四份折回并平均成 8 原子胞。折叠残差 RMS 0.00876348 Å，最大 0.01680306 Å；a=7.007514954 Å。平面 Cr–I 距离统计 {'min': 2.739821803398357, 'max': 2.7526983926510216, 'mean': 2.7449035674244606} Å，I 相对 Cr 层高度 [-1.5710155357197655, 1.5643528371002873, -1.5648129506515227, 1.566959927848048, 1.5729649575282476, -1.5756669100332692] Å。
(16,16) 管含 256 原子（64 Cr），Cr 层半径 30.90756502 Å；Cr–Cr 平面/管距离范围分别为 {'min': 4.041838433162825, 'max': 4.051338101663204, 'mean': 4.045792647602159} / {'min': 4.03895889084905, 'max': 4.051156286470228, 'mean': 4.044711483080953} Å，Cr–I 对应为 {'min': 2.739821803398357, 'max': 2.7526983926510216, 'mean': 2.7449035674244606} / {'min': 2.707828887237398, 'max': 2.779345402008183, 'mean': 2.7445911545275194} Å。训练集 Cr |m| 中位数 3.453365088 μB。Cr 层置于同一圆柱半径，I 保留其相对平均 Cr 层的高度差；管轴沿 z、周期 |a1−a2|，相邻管外壁真空至少 20 Å。
**本结构是理想卷曲、没有弛豫，与论文的结构可能不完全一样。** 这会影响对论文 DFT 的误差，不能把所有差异仅归因于模型。

超胞校正逐 E/O 扇区乘 sqrt((Qreal+Qpad)/(Qreal/c_real+Qpad_ref))；c_real 用真实非 onsite 边数除以各模型 16 个验证结构的平均参考边数，Qpad_ref 同样来自这 16 个结构，batch_size=1。全部推理 fp64、CPU，无训练、无 DFT 自洽。安装、编译兼容选项、PAO/VPS 来源和版本见 install.md。

Slurm 只申请 CPU，显式排除 qdd10nb24a01g1。每阶段先使用 8 核/32G/4 小时试点，后续资源取实测时间、峰值内存、峰值 scratch 的 1.5 倍；不设数组并发上限。任务号、逐任务耗时与峰值记录在 completion.json 和 control/*submission.json。Hamiltonian/S 只在节点本地 scratch 传递，按 k 点拆作业，并由依赖清理任务在完成后删除；最多保留 G160-short/径向这一结构的一对 H 和 S 原始审计输出。

保护校验：680 个文件开始/结束 SHA256 一致：True。覆盖四模型 checkpoint、原图、split、论文源数据和实际读取的三个旧实验文件。未改 HANDOFF、未修改旧实验或其他作业。/share 最终可用字节：3578419642368。
