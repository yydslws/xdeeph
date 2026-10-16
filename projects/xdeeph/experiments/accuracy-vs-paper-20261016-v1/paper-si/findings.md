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
