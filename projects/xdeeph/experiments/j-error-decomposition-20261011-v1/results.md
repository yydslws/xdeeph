DFT 的 J 在固定价带下拟合很稳：J13=-0.094167，95%区间 [-0.095319, -0.093113]，半宽约±1.17%；但换价带最大变33.75%，没通过先定的“所有设置±10%”标准。
旧敏感度算1–288条占据态，精确J算109–288条价带；G96 short/long的一阶和分别是精确价带误差的1.46/1.58倍，所以不能当作精确归因。
这份近似里，short主要偏在Br onsite，long主要残留Ni onsite；轨道是Br p/s、Ni d和semicore p，自旋无关h0占主导。
CrI3可读图没有S，上游原始DFT路径未查实，目前不能补算J；没有找到S不等于确定从未保存过S。

全部7模型、300结构CPU stats-only推理已完成。没有更新HANDOFF、改动旧结果或原有作业；原始预测只在节点本地，统计校验后已删除。

DFT稳定性

| 设置 | 结构数 | 价带（1起算） | DFT J13 | 相对基线 |
|---|---|---|---|---|
| baseline_Huber | 300 | 109–288 | -0.0941668 | -0.00% |
| OLS | 300 | 109–288 | -0.0941564 | -0.01% |
| Huber_threshold_x0.5 | 300 | 109–288 | -0.0943320 | +0.18% |
| Huber_threshold_x2 | 300 | 109–288 | -0.0941690 | +0.00% |
| drop_DFT_audit_outliers | 293 | 109–288 | -0.0936853 | -0.51% |
| valence_shift_-10 | 300 | 99–278 | -0.1259485 | +33.75% |
| valence_shift_+10 | 300 | 119–298 | -0.1000522 | +6.25% |

固定口径：训练300结构、16等权k点，纯方向两个cos特征加截距，J13=-第一系数/27；Huber δ=1.345，初始OLS残差MAD定标。全部区间用结构bootstrap 2000次、seed=20261011，模型和DFT用同一抽样。原始能量单位沿旧结果，推断为eV。DFT区间相对全宽2.34%、半宽1.17%。

固定109–288价带内，换OLS/Huber阈值和去7个训练离群点的变化都≤0.52%。前移10条混入低带，后移10条含未占据带，属于带能定义变化，不是固定窗口的拟合噪声。固定定义下模型欠估远大于DFT抽样不确定度；按先定标准，不能把结论推广为不依赖价带定义的交换常数。

| 模型 | 模型/DFT | 配对95%区间 |
|---|---|---|
| G96-short | -0.0387 | [-0.0810, -0.0010] |
| G96-long | 0.7241 | [0.7027, 0.7480] |
| G160-long | 0.6835 | [0.6583, 0.7097] |
| B16-long | 0.6690 | [0.6477, 0.6920] |
| B20-long | 0.7040 | [0.6894, 0.7206] |
| G96-long-seed43 | 0.5543 | [0.5190, 0.5917] |
| G96-long-seed44 | 0.6704 | [0.6472, 0.6950] |

本轮G96 short比值约−0.039，不能与背景其它口径约0.2混用。完整16模型的区间在formal-paired-bootstrap-J13.csv，54旧mechanism点在bootstrap-J13.csv。

![模型比值](paired-model-ratios.png)

一阶近似与分箱闭合

| 模型 | 一阶/精确价带J误差 | 一阶/占据态差值回归 | 占据态L2余项 |
|---|---|---|---|
| G96-short | 1.455 | 1.000 | 2.79% |
| G96-long | 1.578 | 1.000 | 0.28% |
| G96-long-seed43 | 1.649 | 1.000 | 0.27% |
| G96-long-seed44 | 1.555 | 1.000 | 1.24% |
| G160-long | 1.557 | 1.000 | 0.25% |
| B16-long | 1.468 | 1.000 | 0.18% |
| B20-long | 1.620 | 1.000 | 0.22% |

旧代码构造density=c@c†时包含1–288条全部占据态，故不能用其“解释率”证明价带J误差已被解释。54旧点的一阶/精确范围−39.3到17.5，部分符号相反；接近零的分母也会放大比值。旧散点及逐模型比值在first-order-vs-exact.png和first-order-validity.csv；新7模型逐结构散点另附。Huber非线性还使“分别回归再相减”不严格等于“回归误差”，两种精确数值已分别列在new-inference-first-order-validity.csv。

位置、轨道和Pauli四项每结构最大闭合误差 4.26e-14；共享权重回归也≤1e-8。代数闭合通过，不代表与精确价带误差闭合。

![旧一阶对精确J](first-order-vs-exact.png)

![新逐结构误差](per-structure-first-order-vs-valence.png)

矩阵元拆解：以下都只代表占据态一阶近似

每箱先逐元素计算Re(sens*delta)，再共享总一阶误差的Huber权重回归。bootstrap每次重新拟合总权重；各分类各自加总等于总一阶贡献。正值表示模型J向更不负的方向偏。

| 模型 | Br onsite贡献 [95%CI] | Ni valence onsite贡献 [95%CI] | Ni semicore-touch贡献 [95%CI] |
|---|---|---|---|
| G96-short | +0.09766 [+0.09546, +0.10006] | +0.02874 [+0.02591, +0.03168] | +0.01535 [+0.00303, +0.02315] |
| G96-long | +0.00123 [+0.00061, +0.00186] | +0.02414 [+0.02218, +0.02616] | +0.01563 [+0.01249, +0.01893] |
| G96-long-seed43 | +0.01906 [+0.01700, +0.02110] | +0.02825 [+0.02508, +0.03103] | +0.02184 [+0.01843, +0.02545] |
| G96-long-seed44 | +0.00984 [+0.00888, +0.01103] | +0.02273 [+0.02083, +0.02481] | +0.01570 [+0.01193, +0.01889] |
| G160-long | +0.00300 [+0.00114, +0.00483] | +0.02679 [+0.02424, +0.02917] | +0.01660 [+0.01328, +0.01963] |
| B16-long | +0.00898 [+0.00658, +0.01129] | +0.02384 [+0.02206, +0.02545] | +0.01291 [+0.01067, +0.01495] |
| B20-long | +0.01094 [+0.01022, +0.01169] | +0.01906 [+0.01774, +0.02031] | +0.01519 [+0.01300, +0.01737] |

short→long最明显的是Br onsite减少，Ni valence只小幅改善，Ni semicore没有同步改善。三个G96 long seed的Ni onsite贡献均为正，Br残余差异较大；各long basis也仍有Ni onsite正贡献。hopping远小于onsite。主要箱的配对变化如下，完整所有分箱/模型CI在bin-J13-contributions.csv，所有配对差值CI在paired-bin-model-differences.csv。

| 位置箱 | long−short | 配对95%CI |
|---|---|---|
| Br_onsite | -0.09643 | [-0.09836, -0.09460] |
| Ni_onsite_semicore_touch | +0.00029 | [-0.00718, +0.01239] |
| Ni_onsite_valence | -0.00460 | [-0.00613, -0.00298] |

轨道大头（箱按两端轨道类型合并方向；并非只含onsite）：

| 模型 | 主要轨道箱 | 贡献 [95%CI] |
|---|---|---|
| G96-short | Br_p + Br_p | +0.06687 [+0.06542, +0.06845] |
| G96-short | Br_s + Br_s | +0.03033 [+0.02960, +0.03115] |
| G96-short | Ni_3d + Ni_3d | +0.02784 [+0.02504, +0.03076] |
| G96-long | Ni_3d + Ni_3d | +0.02328 [+0.02134, +0.02528] |
| G96-long | Ni_semicore_p + Ni_semicore_p | +0.01220 [+0.01002, +0.01445] |
| G96-long | Ni_semicore_s + Ni_semicore_s | +0.00342 [+0.00246, +0.00453] |
| G96-long-seed43 | Ni_3d + Ni_3d | +0.02722 [+0.02411, +0.02994] |
| G96-long-seed43 | Ni_semicore_p + Ni_semicore_p | +0.01672 [+0.01426, +0.01926] |
| G96-long-seed43 | Br_p + Br_p | +0.01337 [+0.01197, +0.01477] |
| G96-long-seed44 | Ni_3d + Ni_3d | +0.02189 [+0.02000, +0.02396] |
| G96-long-seed44 | Ni_semicore_p + Ni_semicore_p | +0.01264 [+0.01007, +0.01502] |
| G96-long-seed44 | Br_p + Br_p | +0.00724 [+0.00658, +0.00805] |
| G160-long | Ni_3d + Ni_3d | +0.02586 [+0.02335, +0.02821] |
| G160-long | Ni_semicore_p + Ni_semicore_p | +0.01319 [+0.01084, +0.01531] |
| G160-long | Ni_semicore_s + Ni_semicore_s | +0.00340 [+0.00244, +0.00433] |
| B16-long | Ni_3d + Ni_3d | +0.02300 [+0.02125, +0.02461] |
| B16-long | Ni_semicore_p + Ni_semicore_p | +0.01052 [+0.00891, +0.01192] |
| B16-long | Br_p + Br_p | +0.00648 [+0.00484, +0.00805] |
| B20-long | Ni_3d + Ni_3d | +0.01835 [+0.01703, +0.01960] |
| B20-long | Ni_semicore_p + Ni_semicore_p | +0.01152 [+0.00997, +0.01302] |
| B20-long | Br_p + Br_p | +0.00789 [+0.00741, +0.00839] |

elements_orbital_map只给角动量l、不含主量子数。Ni semicore沿既有索引0,3,4,5；碰到任一semicore端点的onsite交叉项归此箱。Ni d推定3d；其它径向s/p按实际l归组，Br d标为极化，不硬指定n。layer-definitions.json保存完整索引定义。距离为实空间最小像，0.02 Å分壳，含所有有向边；500结构几何和S不变的旧审计已复核。

| 模型 | h0无自旋贡献 [95%CI] | hx+hy+hz贡献 [95%CI] |
|---|---|---|
| G96-short | +0.14240 [+0.12932, +0.15214] | -0.00006 [-0.00016, +0.00005] |
| G96-long | +0.03945 [+0.03469, +0.04436] | +0.00155 [+0.00115, +0.00194] |
| G96-long-seed43 | +0.06865 [+0.06264, +0.07481] | +0.00054 [+0.00030, +0.00076] |
| G96-long-seed44 | +0.04804 [+0.04311, +0.05301] | +0.00022 [+0.00008, +0.00035] |
| G160-long | +0.04540 [+0.04010, +0.05001] | +0.00102 [+0.00072, +0.00129] |
| B16-long | +0.04520 [+0.04130, +0.04865] | +0.00055 [+0.00037, +0.00070] |
| B20-long | +0.04485 [+0.04153, +0.04801] | +0.00032 [+0.00016, +0.00046] |

h0占主导。h0·I只表示矩阵对自旋指标相同，h0仍可随输入磁矩方向变化，因此标量Hamiltonian误差也可改变方向回归J；不能先假定误差必在显式自旋项。自旋相关合计的CI按同次bootstrap相加得到。仅3个独立seed，结构bootstrap不等于更多独立训练seed，不能据此证明跨seed普适性。

![位置](position-contributions.png)

![轨道](orbital-contributions.png)

![自旋](spin-contributions.png)

矩阵元误差大小与敏感度

MAE=平均|复数误差|；相对L1误差=sum|误差|/sum|DFT|，包括全部有向物理元素。下表只列主要位置箱，其它箱和轨道、自旋箱均在bin-matrix-errors.csv；主要箱在全部同类箱内的误差/敏感度排名在major-bin-error-sensitivity-ranks.csv。

| 模型 | 位置箱 | MAE | 相对L1误差 | 平均 abs(sens) |
|---|---|---|---|---|
| G96-short | Br_onsite | 5.338e-04 | 0.102% | 6.579e-03 |
| G96-short | Ni_onsite_semicore_touch | 7.855e-04 | 0.045% | 2.230e-02 |
| G96-short | Ni_onsite_valence | 1.432e-03 | 0.293% | 3.351e-02 |
| G96-long | Br_onsite | 3.872e-04 | 0.074% | 6.579e-03 |
| G96-long | Ni_onsite_semicore_touch | 3.594e-04 | 0.021% | 2.230e-02 |
| G96-long | Ni_onsite_valence | 6.645e-04 | 0.136% | 3.351e-02 |
| G96-long-seed43 | Br_onsite | 4.175e-04 | 0.080% | 6.579e-03 |
| G96-long-seed43 | Ni_onsite_semicore_touch | 3.602e-04 | 0.021% | 2.230e-02 |
| G96-long-seed43 | Ni_onsite_valence | 6.527e-04 | 0.133% | 3.351e-02 |
| G96-long-seed44 | Br_onsite | 3.879e-04 | 0.074% | 6.579e-03 |
| G96-long-seed44 | Ni_onsite_semicore_touch | 3.649e-04 | 0.021% | 2.230e-02 |
| G96-long-seed44 | Ni_onsite_valence | 6.478e-04 | 0.132% | 3.351e-02 |
| G160-long | Br_onsite | 4.050e-04 | 0.077% | 6.579e-03 |
| G160-long | Ni_onsite_semicore_touch | 3.661e-04 | 0.021% | 2.230e-02 |
| G160-long | Ni_onsite_valence | 6.525e-04 | 0.133% | 3.351e-02 |
| B16-long | Br_onsite | 3.973e-04 | 0.076% | 6.579e-03 |
| B16-long | Ni_onsite_semicore_touch | 3.567e-04 | 0.020% | 2.230e-02 |
| B16-long | Ni_onsite_valence | 6.459e-04 | 0.132% | 3.351e-02 |
| B20-long | Br_onsite | 3.964e-04 | 0.076% | 6.579e-03 |
| B20-long | Ni_onsite_semicore_touch | 3.565e-04 | 0.020% | 2.230e-02 |
| B20-long | Ni_onsite_valence | 6.418e-04 | 0.131% | 3.351e-02 |

Ni onsite既有较大MAE也有较高敏感度。但long的Ni onsite MAE约减半，semicore J贡献几乎不变；short的Br onsite MAE比Ni valence小、平均敏感度也更小，却贡献最大。因此主因不能简化为“MAE大”或“平均敏感度高”：误差与sens的乘积怎样随磁方向变化更关键。该结论描述实际统计关系，不冒充因果证据。

CrI3 overlap只读检查

可读训练图980结构，train588，固定split所有ID都能在图内对应；overlap字段为0，可验证S覆盖数为0。README路径/data/home/deeph/work/xDeepH/CrI3/graph链接到/small_file/home/deeph/xDeepH/CrI3/graph，该处只有HwithM缓存。旧训练配置inputs_dir=/home/deeph/work/Wangzx/xDeepH，对应/data和/small_file路径都不存在。限定范围搜索只找到已知CrI3图目录，多处权限不足保存在control/CrI3-source-search-errors.txt；不能证明全盘无S。原始DFT结构ID映射和S覆盖尚未查实，故没做1结构S正定/广义本征值测试。

补算步骤：先由数据所有者定位原始OpenMX .scfout或DeepH overlaps.h5，核对980结构的ID、原子顺序、晶格、edge_key和轨道顺序。有scfout就重做原OpenMX/DeepH后处理导出H/S；若scfout丢失且没有S备份，需恢复原数据或重跑原DFT。随后先验1结构S正定、本征值、残差，再另建HSwithM图保留原split，按NiBr2同样CPU方法做谱和方向回归（CrI3价带/filling需依据其电子数定义）。

已有原始文件时，980结构的后处理/构图估计小时量级到一天，需单结构pilot校准。若要重跑DFT，缺少原输入和耗时记录，不能可靠报工时。之后模型推理也先做CPU pilot估算。本轮未构图、未算CrI3 J，未写/data或datasets。

执行与保护

7模型采用storage-slim v2的Task/model/infer/finish接口，任务脚本内只重绑定持久输出根目录，没有改入口。N3 fp64、bs1、float64磁矩、complex128输出、diffusion_iterations=2；设备回执均cpu:0。整批提交估算0.593 GiB，实际实验目录约17.0 MiB；/share结束剩余约557.0 GiB。
preservation-check.json记录634个源文件起止SHA256，全部一致。覆盖HANDOFF、选定epoch的params/states、split、输入图、sensitivities及读取旧结果。推理回执在models/*/receipt.json，验证表在inference-verification.csv；原始预测及模型临时副本均已由新入口在节点本地删除。Slurm站点强制日志写/share/lws/slurm，是调度器自动创建路径；本任务新脚本、统计、图和结论均在本实验目录。
