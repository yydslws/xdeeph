结论：在本次完整测试集上，差距主要体现为当前模型预测误差更低，已检验的复数处理、补零和平均权重差异不能解释 4.62–18.78 倍差距；但已读取的论文正文和补充材料未给出足够精确的 MAE 定义与逐样本 split，尚不能证明在完全相同的论文评测协议下也提升同样倍数。

MAE（平均绝对误差）是预测 Hamiltonian 与 DFT 标签的逐元素绝对差均值；eV 乘1000得到 meV，复数处理和纳入元素范围在下文逐一明确。“论文/我们”倍数是论文 test MAE 除以本次 test MAE，越大仅表示两数差距越大。参数量表示可学习标量的数量；球谐最高阶 lmax 表示纳入的最大角动量表示阶数。

本实验只做 CPU、fp64、batch_size=1 推理，无训练。每个模型使用自己的固定 test split，NiBr2 100 个、CrI3 196 个；四个同材料模型各自 split 的集合是否相同见下文。论文验证集误差与我们的验证集误差不是本报告的比较对象：下面统一比较论文 test 均值与我们重测的 test 均值。

## 论文证据

页码约定：正文内印刷页码；PDF 页码比印刷页码大 1（PDF 第 1 页是 Nature 封面）。

补充材料没有给出可复现的 MAE 数学定义。以下项目均为“补充材料里没有”：哪些原子对/哪些矩阵元纳入平均、是否纳入轨道块补零、复数取模还是实虚分开、结构平均还是矩阵元合并平均。图中的测试样本 MAE 分布与“averaged MAE”支持逐样本统计的理解，但不能据此反推样本内部定义或最终权重。

印刷第 5 页（PDF 第 6 页），Supplementary Figure 2 原文：
> Performance of xDeepH on studying monolayer NiBr2. Distribution of the mean absolute error (MAE) of the Hamiltonian matrix element for test sets of monolayer NiBr2. The averaged MAE is 0.56 meV.

印刷第 6 页（PDF 第 7 页），Supplementary Figure 5 原文：
> Performance of xDeepH on studying monolayer CrI3. Distribution of the MAE of the Hamiltonian matrix element for test sets of monolayer CrI3. The averaged MAE is 0.36 meV.

![补充图2：NiBr2测试集误差分布](/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/paper-si/supplementary-figure-2.png)

![补充图5：CrI3测试集误差分布](/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/paper-si/supplementary-figure-5.png)

两图横轴为 MAE (meV)，纵轴为 Count。图 2 横轴标注 0.500、0.525、0.550、0.575、0.600，纵轴标注 0、2、4、6、8、10、12、14；图 5 横轴标注 0.32、0.34、0.36、0.38、0.40，纵轴标注 0、5、10、15、20、25。图内没有逐结构误差数值、精确分位数或精确极值列表，不将柱形位置估读成精确数值。渲染核对见 page-06.png 和 page-07.png。

印刷第 11 页（PDF 第 12 页），Supplementary Table 3 原文：
> Number of parameters of neural network models and the data splitting used for training, validation and test, respectively, in each dataset.

| System | Number of parameters | ntraining | nvalidation | ntest |
|---|---:|---:|---:|---:|
| Monolayer NiBr2 | 2125259 | 300 | 100 | 100 |
| Monolayer CrI3 | 2126632 | 588 | 196 | 196 |
| Bilayer CrI3 | 2126632 | 1498 | 499 | 499 |

训练设置：学习率、降学习率规则、总训练轮数、网络层数、球谐最高阶、神经网络截断半径、训练浮点精度，补充材料里没有。印刷第 10 页（PDF 第 11 页）的 Supplementary Table 2 仅在 basis-size efficiency 测试上下文写明：
> The neural-network training is performed on an NVIDIA RTX 3090 GPU with a batch size of 1.

为补足设置对比，另从论文正文 HTML 的 Methods / Details of neural network training 摘录（HTML 无固定页码；不得当作补充材料原文）：
> l = 0 to l = 4 was used for Ylm(rij) and Ylm(mi). The neural network we use included three vertex layers, three edge layers and three magnetic moment layers.
> Training was performed on an NVIDIA RTX 3090 graphics processing unit with a batch size of 1. The initial learning rate was set to be 0.002, which decreases by a factor of 0.5 when the loss does not decrease after 120 epochs.
> For NiBr2, we found that the deep learning model without E3LayerNorm can achieve slightly lower loss. As a result, we used the model without E3LayerNorm for this dataset, which brings a small difference in the number of parameters.

正文 Our approach 对损失的原文：
> The xDeepH model is trained using DFT datasets by minimizing the loss function defined as the mean-squared errors of the DFT Hamiltonian matrix elements.

MSE 是平方误差均值，是训练目标，不等于本任务比较的 MAE，不能用 MSE 或 sqrt(MSE) 替代 0.56/0.36 meV。

正文 Dataset preparation 原文：
> All datasets are randomly divided into training, validation and test sets with a ratio of 6:2:2.

正文没有提供确切总训练轮数、训练浮点精度或一个明确的网络邻居截断半径。DFT calculations 中 Ni/Cr 的轨道截断 6 bohr、Br/I 的 7 bohr 是原子轨道参数，不直接冒充网络截断半径。正文 CrI3 数据生成写 1000 个构型，补充表 3 实际划分合计 980；本实验如实记录两者，不猜另外 20 个去向。同样不能仅凭 6:2:2 和样本数相同就宣称论文与我们使用相同 split。


补充材料收据：登录节点 `qdd10nbj06c04` 下载，3,026,282 字节，SHA256 `2beeed29e716f7ba1ce43b9b18d82a335ebe60db461f585b3e417d1be2a1acac`。原始网址：https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM1_ESM.pdf。正文网址：https://www.nature.com/articles/s43588-023-00424-3 。本地保存 PDF、正文 HTML、逐页提取文字与图页渲染，便于复查。

## 指标定义与实测误差

MAE（平均绝对误差）是预测 Hamiltonian 与图内 DFT 标签之间的绝对差之和除以元素数；eV 乘 1000 转为 meV。所有变体使用同一批原始预测、原版厄米后处理（target_symmetrize=true），不重新训练、不改网络归一化，不因算法不同重新推理。只统计输入图已有 edge_key 原子对，不虚构图外零块。

a（当前算法，复用 bs4-model-fix-check 的写法）：将图标签从四个自旋块还原为物理矩阵，在 shape_mask & mask 有效监督元素上算 |Hpred−HDFT|=sqrt(ΔRe²+ΔIm²)，每个复数算一个元素。只计算存在的原子对块，排除轨道补零；“先结构后平均”给每个结构同样权重，“矩阵元合并”用总绝对差除以总有效元素数。

b：在相同有效元素上算 (Σ|ΔRe|+Σ|ΔIm|)/(2N)，实部、虚部各算一个数，零值分量也计入分母。数学上 b/a 在 [1/2, 1/√2] 内，改用这种定义只会让我们的数值更小，不能把我们的低 MAE 放大到论文值。

c：保持 a 的有效监督集合，另外把每个已有块补到 common_orbital_num 的轨道补零位置计入分母；补零预测和标签都为 0，故分子不变，分母 N+Npadding。HDF5 本来只保存物理块，这里显式零扩展，不能将此数值说成网络对未保存 padding 通道的原始误差。另列 physical_all（所有物理矩阵元，包含未监督位置）及 padded_all（所有物理矩阵元再补零）作口径核查；实虚拆分同理。CSV 保留全部 8 种集合/复数口径 × 2 种聚合，另给 e 缺失标记。

d：两种聚合都在表中列出；结构平均为 S⁻¹Σs(Σe error/Ns)，矩阵元合并为 ΣsΣe error/Σs Ns。e（论文精确算法）：补充材料里没有足够定义，不能猜；留空，不将 a 或 b 冒称论文算法。

“论文/我们”用论文 test MAE 0.56 或 0.36 meV 除以同一行我们的 test MAE，仅表示数值比例；不包含未公开协议差异的校正。每格写“MAE meV / 倍数”。

| 材料 | 模型 | 聚合 | a 有效复数 | b 实虚分开 | c 有效+补零 | 论文 meV |
|---|---|---|---:|---:|---:|---:|
| NiBr2 | NiBr2-G160-short | 先结构后平均 | 0.06547573 / 8.55× | 0.03687070 / 15.19× | 0.05649386 / 9.91× | 0.56 |
| NiBr2 | NiBr2-G160-short | 矩阵元合并 | 0.06547573 / 8.55× | 0.03687070 / 15.19× | 0.05649386 / 9.91× | 0.56 |
| NiBr2 | NiBr2-B20-short | 先结构后平均 | 0.07397404 / 7.57× | 0.04146880 / 13.50× | 0.06382638 / 8.77× | 0.56 |
| NiBr2 | NiBr2-B20-short | 矩阵元合并 | 0.07397404 / 7.57× | 0.04146880 / 13.50× | 0.06382638 / 8.77× | 0.56 |
| NiBr2 | NiBr2-G160-long | 先结构后平均 | 0.03000709 / 18.66× | 0.01719420 / 32.57× | 0.02589076 / 21.63× | 0.56 |
| NiBr2 | NiBr2-G160-long | 矩阵元合并 | 0.03000709 / 18.66× | 0.01719420 / 32.57× | 0.02589076 / 21.63× | 0.56 |
| NiBr2 | NiBr2-B16-long | 先结构后平均 | 0.02981223 / 18.78× | 0.01706773 / 32.81× | 0.02572263 / 21.77× | 0.56 |
| NiBr2 | NiBr2-B16-long | 矩阵元合并 | 0.02981223 / 18.78× | 0.01706773 / 32.81× | 0.02572263 / 21.77× | 0.56 |
| CrI3 | CrI3-G160-short-seed42 | 先结构后平均 | 0.07788839 / 4.62× | 0.04461143 / 8.07× | 0.06902026 / 5.22× | 0.36 |
| CrI3 | CrI3-G160-short-seed42 | 矩阵元合并 | 0.07788839 / 4.62× | 0.04461143 / 8.07× | 0.06902026 / 5.22× | 0.36 |
| CrI3 | CrI3-B16-short-seed42 | 先结构后平均 | 0.07750130 / 4.65× | 0.04436401 / 8.11× | 0.06867724 / 5.24× | 0.36 |
| CrI3 | CrI3-B16-short-seed42 | 矩阵元合并 | 0.07750130 / 4.65× | 0.04436401 / 8.11× | 0.06867724 / 5.24× | 0.36 |
| CrI3 | CrI3-G160-long-seed42 | 先结构后平均 | 0.04494174 / 8.01× | 0.02590374 / 13.90× | 0.03982481 / 9.04× | 0.36 |
| CrI3 | CrI3-G160-long-seed42 | 矩阵元合并 | 0.04494174 / 8.01× | 0.02590374 / 13.90× | 0.03982481 / 9.04× | 0.36 |
| CrI3 | CrI3-B16-long-seed42 | 先结构后平均 | 0.04517829 / 7.97× | 0.02600474 / 13.84× | 0.04003443 / 8.99× | 0.36 |
| CrI3 | CrI3-B16-long-seed42 | 矩阵元合并 | 0.04517829 / 7.97× | 0.02600474 / 13.84× | 0.04003443 / 8.99× | 0.36 |

补充口径（同一预测，每格仍为 meV / 论文倍数）：

| 模型 | 聚合 | c 实虚+补零 | 所有物理复数 | 所有物理实虚 | 全补零复数 | 全补零实虚 |
|---|---|---:|---:|---:|---:|---:|
| NiBr2-G160-short | 结构 | 0.03181283 / 17.60× | 0.06444309 / 8.69× | 0.03628920 / 15.43× | 0.05572343 / 10.05× | 0.03137899 / 17.85× |
| NiBr2-G160-short | 元素 | 0.03181283 / 17.60× | 0.06444309 / 8.69× | 0.03628920 / 15.43× | 0.05572343 / 10.05× | 0.03137899 / 17.85× |
| NiBr2-B20-short | 结构 | 0.03578017 / 15.65× | 0.07280737 / 7.69× | 0.04081478 / 13.72× | 0.06295596 / 8.90× | 0.03529222 / 15.87× |
| NiBr2-B20-short | 元素 | 0.03578017 / 15.65× | 0.07280737 / 7.69× | 0.04081478 / 13.72× | 0.06295596 / 8.90× | 0.03529222 / 15.87× |
| NiBr2-G160-long | 结构 | 0.01483553 / 37.75× | 0.02953384 / 18.96× | 0.01692303 / 33.09× | 0.02553768 / 21.93× | 0.01463321 / 38.27× |
| NiBr2-G160-long | 元素 | 0.01483553 / 37.75× | 0.02953384 / 18.96× | 0.01692303 / 33.09× | 0.02553768 / 21.93× | 0.01463321 / 38.27× |
| NiBr2-B16-long | 结构 | 0.01472640 / 38.03× | 0.02934206 / 19.09× | 0.01679855 / 33.34× | 0.02537184 / 22.07× | 0.01452557 / 38.55× |
| NiBr2-B16-long | 元素 | 0.01472640 / 38.03× | 0.02934206 / 19.09× | 0.01679855 / 33.34× | 0.02537184 / 22.07× | 0.01452557 / 38.55× |
| CrI3-G160-short-seed42 | 结构 | 0.03953211 / 9.11× | 0.07788839 / 4.62× | 0.04461143 / 8.07× | 0.06902026 / 5.22× | 0.03953211 / 9.11× |
| CrI3-G160-short-seed42 | 元素 | 0.03953211 / 9.11× | 0.07788839 / 4.62× | 0.04461143 / 8.07× | 0.06902026 / 5.22× | 0.03953211 / 9.11× |
| CrI3-B16-short-seed42 | 结构 | 0.03931286 / 9.16× | 0.07750130 / 4.65× | 0.04436401 / 8.11× | 0.06867724 / 5.24× | 0.03931286 / 9.16× |
| CrI3-B16-short-seed42 | 元素 | 0.03931286 / 9.16× | 0.07750130 / 4.65× | 0.04436401 / 8.11× | 0.06867724 / 5.24× | 0.03931286 / 9.16× |
| CrI3-G160-long-seed42 | 结构 | 0.02295442 / 15.68× | 0.04494174 / 8.01× | 0.02590374 / 13.90× | 0.03982481 / 9.04× | 0.02295442 / 15.68× |
| CrI3-G160-long-seed42 | 元素 | 0.02295442 / 15.68× | 0.04494174 / 8.01× | 0.02590374 / 13.90× | 0.03982481 / 9.04× | 0.02295442 / 15.68× |
| CrI3-B16-long-seed42 | 结构 | 0.02304392 / 15.62× | 0.04517829 / 7.97× | 0.02600474 / 13.84× | 0.04003443 / 8.99× | 0.02304392 / 15.62× |
| CrI3-B16-long-seed42 | 元素 | 0.02304392 / 15.62× | 0.04517829 / 7.97× | 0.02600474 / 13.84× | 0.04003443 / 8.99× | 0.02304392 / 15.62× |

各模型的有效元素数范围、补零数量及 mask 排除数量保存在 control/metric-checks.json；逐结构的分子和分母保存在 per-structure.csv，可独立复算所有平均。

NiBr2 四个模型的 test ID 集合一致：True；每个模型均检查 test 与 train/validate 无交集。该检查只针对我们自己的 split，不能据此断言与论文作者的划分一致。

CrI3 四个模型的 test ID 集合一致：True；每个模型均检查 test 与 train/validate 无交集。该检查只针对我们自己的 split，不能据此断言与论文作者的划分一致。

有效元素数核对：NiBr2-G160-short 每结构 1,294,056–1,294,056 个，未监督物理元素合计 2,073,600；NiBr2-B20-short 每结构 1,294,056–1,294,056 个，未监督物理元素合计 2,073,600；NiBr2-G160-long 每结构 1,294,056–1,294,056 个，未监督物理元素合计 2,073,600；NiBr2-B16-long 每结构 1,294,056–1,294,056 个，未监督物理元素合计 2,073,600；CrI3-G160-short-seed42 每结构 1,300,064–1,300,064 个，未监督物理元素合计 0；CrI3-B16-short-seed42 每结构 1,300,064–1,300,064 个，未监督物理元素合计 0；CrI3-G160-long-seed42 每结构 1,300,064–1,300,064 个，未监督物理元素合计 0；CrI3-B16-long-seed42 每结构 1,300,064–1,300,064 个，未监督物理元素合计 0。

## 设置对比

参数量是 variables.json 中记录的 params_size（可学习标量参数总数），论文数值取补充表 3；不能用 checkpoint 文件字节数当参数量。我们的 num_blocks 与论文 vertex/edge/magnetic moment layers 属于不同架构计数，分别保留原名；lmax 为配置特征的最高球谐表示阶数。训练轮数区分日志实际最后 epoch、所选最佳 checkpoint epoch 和配置 max_epoch，不能把预算上限当成实际训练量。

| 设置 | 论文 NiBr2 | 论文 CrI3 | 我们 NiBr2 | 我们 CrI3 |
|---|---|---|---|---|
| 参数量 | 2,125,259 | 2,126,632 | 15,207,528–15,327,336 | 22,426,218–22,601,322 |
| 层数 | 3 vertex + 3 edge + 3 magnetic（正文） | 同左 | num_blocks=3 | num_blocks=5 |
| 最高球谐阶数 | lmax=4（正文） | lmax=4（正文） | 特征 lmax=5 | 特征 lmax=5 |
| 截断半径 | 补充材料里没有；正文未明确网络数值 | 同左 | basis_rmax=7.5 Å；Gaussian=7.2 Å；third_center=6 Å | 同左 |
| 初始学习率 | 0.002（正文） | 0.002（正文） | 0.00025 | 0.0005 |
| 学习率调度 | loss 连续120 epochs不降则乘0.5（正文） | 同左 | warmup_cosine_decay | warmup_cosine_decay |
| 训练轮数 | 补充材料里没有；正文也未给总轮数 | 同左 | short 最后144/best143；long 最后661/best661 | short 最后74/best74；long 最后338/best338 |
| batch size | 1（正文；SI表2效率测试同为1） | 1 | 1 | 1 |
| train/validation/test | 300/100/100 | 588/196/196 | 300/100/100 | 588/196/196 |
| 训练精度 | 补充材料里没有；正文也未说明 | 同左 | fp32 | fp32 |
| 本次推理精度 | 未说明（论文） | 未说明（论文） | CPU fp64 | CPU fp64 |
| 训练目标 | MSE（正文） | MSE（正文） | MAE，Muon 优化器 | MAE，Muon 优化器 |

我们的短预算 warmup=1000 steps、decay=44000 steps；长预算 warmup=4000、decay=202000；wcd_init_scale=0.01、wcd_end_scale=0.0001、min_learning_rate_scale=0.001，按配置原名保留。step 指优化器更新次数，epoch 指遍历训练集一轮，两者不能直接互换。Gaussian 和 Bessel 使用不同径向基；参数详见 settings.csv 与各源模型 train.toml。我们的 cutoff 配置分别控制径向基与 third-center 范围，不能直接认作与论文未公开的网络半径相同。

| 正式模型 | 参数量 | 实际最后 epoch | best epoch | 配置 max_epoch |
|---|---:|---:|---:|---:|
| NiBr2-G160-short | 15,327,336 | 144 | 143 | 3000 |
| NiBr2-B20-short | 15,210,856 | 144 | 143 | 3000 |
| NiBr2-G160-long | 15,327,336 | 661 | 661 | 3000 |
| NiBr2-B16-long | 15,207,528 | 661 | 661 | 3000 |
| CrI3-G160-short-seed42 | 22,601,322 | 74 | 74 | 10000 |
| CrI3-B16-short-seed42 | 22,426,218 | 74 | 74 | 10000 |
| CrI3-G160-long-seed42 | 22,601,322 | 338 | 338 | 10000 |
| CrI3-B16-long-seed42 | 22,426,218 | 338 | 338 | 10000 |

## 如何解释差距

已枚举的定义差异都不足以把当前误差放大到论文：实虚分开和纳入零补位会降低数值；结构权重的实际影响可由两行聚合直接比较。我们的网络约为论文的 NiBr2 7.16–7.21 倍、CrI3 10.55–10.63 倍参数，最高特征阶数更高，优化器、损失和调度也不同；long 模型在同材料固定 test 上相对 short 的改善可支持当前训练方案确有更低预测误差。容量或某个训练设置各自贡献了多少，不能从本次无训练观察中做因果拆分。

严格的“比论文模型更准”仍有边界：未取得论文的评测实现、原始逐结构预测和逐样本 split；相同材料、样本数、6:2:2 比例不等于相同测试样本。论文 CrI3 同一原子构型有多种磁构型且随机划分，故本次同分布测试结果也不能外推为全新原子构型的泛化提升。fp64 推理不意味着模型是 fp64 训练，更不恢复原始 DFT 数据或存储图已经舍入掉的精度。

## 作业、存储与保护校验

单个试点作业依次跑 CrI3-G160-short-seed42 和 NiBr2-G160-short 的完整 test；不丢弃有效试点预测。其余六个正式模型的 CPU=8×1.5=12，内存按单个试点作业运行中 sstat 观测 MaxRSS 与进程采样峰值中的较大值×1.5，时间、scratch 预约按同材料试点实测耗时/峰值×1.5向上取整；无并发上限。集群只有 gpu 名称的分区，但未请求 GPU/GRES，且 CUDA_VISIBLE_DEVICES 为空、JAX_PLATFORMS=cpu；所有计算任务排除 qdd10nb24a01g1。

| 模型 | 作业号 | 节点 | 耗时秒 | 峰值 RSS GiB | 峰值 scratch GiB |
|---|---|---|---:|---:|---:|
| NiBr2-G160-short | 23518 | qdd10nb24a09g1 | 255.95 | 6.340 | 3.643 |
| NiBr2-B20-short | 23521 | qdd10nb24a09g1 | 261.32 | 6.200 | 3.642 |
| NiBr2-G160-long | 23522 | qdd10nb24a09g1 | 262.30 | 6.283 | 3.643 |
| NiBr2-B16-long | 23523 | qdd10nb24a09g1 | 260.16 | 6.325 | 3.642 |
| CrI3-G160-short-seed42 | 23518 | qdd10nb24a09g1 | 479.55 | 8.086 | 6.670 |
| CrI3-B16-short-seed42 | 23524 | qdd10nb24a09g1 | 487.11 | 8.055 | 6.669 |
| CrI3-G160-long-seed42 | 23525 | qdd10nb24a09g1 | 486.28 | 8.103 | 6.670 |
| CrI3-B16-long-seed42 | 23526 | qdd10nb24a09g1 | 490.76 | 8.102 | 6.669 |

正式资源预约：

| 模型 | CPU 核数 | 内存 MiB | 时间上限分钟 | scratch 字节 |
|---|---:|---:|---:|---:|
| NiBr2-B20-short | 12 | 22129 | 7 | 5867127030 |
| NiBr2-G160-long | 12 | 22129 | 7 | 5867127030 |
| NiBr2-B16-long | 12 | 22129 | 7 | 5867127030 |
| CrI3-B16-short-seed42 | 12 | 22129 | 12 | 10743377255 |
| CrI3-G160-long-seed42 | 12 | 22129 | 12 | 10743377255 |
| CrI3-B16-long-seed42 | 12 | 22129 | 12 | 10743377255 |

RSS 为0.5秒采样的父/子进程RSS总和，可能包含共享页；scratch 为0.5秒采样的本任务目录文件大小峰值。Slurm sacct 记账数据库在试点结束时不可连接，提交脚本曾因此失败（23520），已改用保存的运行中 sstat 观测峰值 15,106,168 KiB，取其与进程 RSS 较大者再乘 1.5。control/pilot-slurm-live-memory.json 保存原始观测，control/pilot-memory.json 保存资源依据；记账命令返回及各任务 scontrol 状态保存在 control/。sstat 观测不是最终记账峰值，采样可能遗漏瞬时峰值。空间预约复用 smoothness-hopping-bands 所用共享锁协议，扣除其他作业尚未兑现的预约，空间不足等待，不清理他人缓存。

/share 事前新增上限512 MiB，低于20 GiB，因此未使用 --confirm-over-20gib。所有原始推理 H 在节点本地 scratch 计算完即删除，仅保留 1 个结构的审计 H；旧实验文件、checkpoint、图与 split 结束 SHA256 校验 269 个全部一致。未更新 HANDOFF，未修改/取消其他作业。作业号、耗时、下载 SHA256 与保护校验摘要见 completion.json。
