# 海森堡bootstrap、新增磁能曲线与seed补充

能量单位：**原始单位（推断为 eV）**。全部CPU；新增推理N3 fp64、batch_size=1、float64磁矩，complex128输出已检查。旧结果/HANDOFF哈希未变。目标仍为4×4等权网格最低288条spinor能带和，交换项是该能量的经验拟合参数。

## 1 参照bootstrap不确定度

300训练结构有放回抽300个，1000次，seed20261010，三种模型用相同重采样索引；每次重新拟合/训练标准化。保持此前模型形式与选定扩展项不变；未在bootstrap中重新进行CV项选择。95%区间为逐点百分位数2.5/97.5%，不包含模型形式选择、DFT标签和神经网络seed的不确定度。

| 参照 | k | 点估计 | 95%下界 | 95%上界 |
| --- | --- | --- | --- | --- |
| cos_shell_only | 1 | 0.09945562 | 0.09693335 | 0.1017583 |
| cos_shell_only | 2 | 0 | 0 | 0 |
| cos_full | 1 | 0.08554931 | 0.07911289 | 0.09200898 |
| cos_full | 2 | 0.00045643 | 2.216846e-05 | 0.001347078 |
| extended_1000 | 1 | 0.09031901 | 0.08382834 | 0.09622861 |
| extended_1000 | 2 | 0.01636759 | 0.01056699 | 0.02147335 |

纯双线性沿固定模长单原子大圆的k2解析上恒为0；这里报告[0,0]，raw bootstrap FFT中的约1e-17和直接能量FFT中的约1e-13是浮点舍入，不作为物理不确定度。纯双线性只含单位方向双线性交换；完整特征回归还含9个Ni模长与净磁化；扩展模型含实际磁矩双线性交换、同样的模长/净磁化特征和CV保留的壳层1+3双二次项。

![CI](original-circle-reference-CI.png)

| 模型 | k1 | 纯双线性区间内 | 完整特征区间内 | 扩展区间内 |
| --- | --- | --- | --- | --- |
| G96-short | 0.01975683 | False | False | False |
| G128-short | 0.02095301 | False | False | False |
| G160-short | 0.01120786 | False | False | False |
| B12-short | 0.02645027 | False | False | False |
| B16-short | 0.02620436 | False | False | False |
| B20-short | 0.0388446 | False | False | False |
| G96-long | 0.00801577 | False | False | False |
| G128-long | 0.07524047 | False | False | False |
| G160-long | 0.08177882 | False | True | False |
| B12-long | 0.01957563 | False | False | False |
| B16-long | 0.06129975 | False | False | False |
| B20-long | 0.07943276 | False | True | False |
| G96-short-seed43 | 0.05361467 | False | False | False |
| G96-short-seed44 | 0.03799599 | False | False | False |
| G96-long-seed43 | 0.03814982 | False | False | False |
| G96-long-seed44 | 0.05556472 | False | False | False |

## 2 新增两结构×三Ni

从此前4个正式validation结构中预先取265、294，各取Ni0、Ni4、Ni8，优先复用已有正式图缓存；未按本次曲线振幅筛选。这是便利样本，不是随机代表性样本，265在此前能量误差分析中较小。每个原子用原始磁矩方向与tangent_basis选择的首个Cartesian轴投影切向量张成第一大圆；72个5°角度+精确闭合点。只旋转选定Ni方向，所有原子模长、其他原子方向、几何及S不变。与旧结构256–Ni0合计7条曲线；同时提供仅新增6条的分布。FFT只用72独立角度，振幅2|c_k|。每个模型都检查所有角度在填充288处有正全局能隙。

![ratio distributions](k1-ratio-distributions.png)

![six curves](six-new-magnetic-energy-curves.png)

| 模型 | 参照 | 7条比值中位数 | 范围 |
| --- | --- | --- | --- |
| G96-short | cos_shell_only | 0.1576312 | 0.03365806 – 0.5164075 |
| G96-short | cos_full | 0.1765806 | 0.03834535 – 0.6543866 |
| G96-short | extended_1000 | 0.1695461 | 0.03656689 – 0.5811052 |
| G128-short | cos_shell_only | 0.1781046 | 0.08788177 – 1.373046 |
| G128-short | cos_full | 0.1995151 | 0.09968803 – 1.73991 |
| G128-short | extended_1000 | 0.191567 | 0.09496616 – 1.545067 |
| G160-short | cos_shell_only | 0.112692 | 0.07547132 – 1.421457 |
| G160-short | cos_full | 0.1310105 | 0.08490253 – 1.801257 |
| G160-short | extended_1000 | 0.1240919 | 0.08132623 – 1.599543 |
| B12-short | cos_shell_only | 0.212034 | 0.02423732 – 0.7136713 |
| B12-short | cos_full | 0.2387323 | 0.02726611 – 0.9043574 |
| B12-short | extended_1000 | 0.2294916 | 0.0261176 – 0.803083 |
| B16-short | cos_shell_only | 0.2122042 | 0.1010568 – 1.615469 |
| B16-short | cos_full | 0.2377139 | 0.1146331 – 2.047107 |
| B16-short | extended_1000 | 0.228244 | 0.1092033 – 1.817862 |
| B20-short | cos_shell_only | 0.1637924 | 0.09695275 – 1.182047 |
| B20-short | cos_full | 0.1844164 | 0.1086077 – 1.497878 |
| B20-short | extended_1000 | 0.177278 | 0.1042811 – 1.330139 |
| G96-long | cos_shell_only | 0.4826696 | 0.08059645 – 0.5393239 |
| G96-long | cos_full | 0.5475128 | 0.09369766 – 0.6494385 |
| G96-long | extended_1000 | 0.521579 | 0.08874953 – 0.5837284 |
| G128-long | cos_shell_only | 0.5533382 | 0.2141196 – 0.7565231 |
| G128-long | cos_full | 0.6198567 | 0.2713303 – 0.8794984 |
| G128-long | extended_1000 | 0.5951633 | 0.2409454 – 0.8330524 |
| G160-long | cos_shell_only | 0.7262217 | 0.4111973 – 1.450121 |
| G160-long | cos_full | 0.8169734 | 0.4684616 – 1.83758 |
| G160-long | extended_1000 | 0.7825605 | 0.4467342 – 1.631799 |
| B12-long | cos_shell_only | 0.423795 | 0.1968278 – 0.666504 |
| B12-long | cos_full | 0.4828136 | 0.2288228 – 0.7497931 |
| B12-long | extended_1000 | 0.4604207 | 0.2167388 – 0.71821 |
| B16-long | cos_shell_only | 0.7458711 | 0.6163528 – 0.8882968 |
| B16-long | cos_full | 0.8630389 | 0.70823 – 0.9950816 |
| B16-long | extended_1000 | 0.8221597 | 0.6753822 – 0.9554403 |
| B20-long | cos_shell_only | 0.7065939 | 0.4786314 – 0.8738572 |
| B20-long | cos_full | 0.7915357 | 0.5775602 – 0.9830581 |
| B20-long | extended_1000 | 0.760003 | 0.5385963 – 0.9416493 |
| G96-short-seed43 | cos_shell_only | 0.3572883 | 0.1345385 – 1.442947 |
| G96-short-seed43 | cos_full | 0.4052874 | 0.151479 – 1.828488 |
| G96-short-seed43 | extended_1000 | 0.3860903 | 0.1456155 – 1.623725 |
| G96-short-seed44 | cos_shell_only | 0.2317908 | 0.1239575 – 1.362457 |
| G96-short-seed44 | cos_full | 0.2607564 | 0.1395656 – 1.726493 |
| G96-short-seed44 | extended_1000 | 0.2497727 | 0.1341633 – 1.533152 |
| G96-long-seed43 | cos_shell_only | 0.4369761 | 0.3130487 – 0.606003 |
| G96-long-seed43 | cos_full | 0.4919981 | 0.3521685 – 0.687415 |
| G96-long-seed43 | extended_1000 | 0.4729539 | 0.3373343 – 0.6548546 |
| G96-long-seed44 | cos_shell_only | 0.4592428 | 0.351798 – 0.5586886 |
| G96-long-seed44 | cos_full | 0.5240573 | 0.3990594 – 0.6495052 |
| G96-long-seed44 | extended_1000 | 0.497054 | 0.3801574 – 0.6152052 |

[所有模型×结构×原子的k1/k2](all-model-all-circle-Fourier.csv)、[三参照对应值](../reference-Fourier-all-seven-circles.csv)、[逐曲线比值](k1-reference-ratio-per-circle.csv)、[全部7条与新增6条的分布](k1-reference-ratio-distributions.csv)、[逐曲线CI判断](k1-reference-CI-membership-all-circles.csv)。比值用参照点估计为分母；不把单一路径/汇总特征回归参照当作该路径的DFT真值。

## 3 NiBr2 long及CrI3 seed

CrI3无重叠S，严格只测se-taylor-v1-fp64-x64in DTR：原4validation结构×2切向方向，固定H(0)三次Taylor拟合的归一化残差算术平均，DTR为无量纲，和能量单位不同。seed42复用既有fp64-x64in预测/指标；新seed CPU推理使用同一84状态输入和同一loss/shape/canonical masks及评分代码。

| CrI3配置 | seed | validation H MAE | DTR（无量纲） |
| --- | --- | --- | --- |
| G128-long | 42 | 4.936064e-05 | 9.814124e-05 |
| G128-long | 43 | 4.999735e-05 | 0.0001353285 |
| G128-long | 44 | 4.922976e-05 | 3.949567e-05 |
| G128-short | 42 | 8.222148e-05 | 1.971975e-06 |
| G128-short | 43 | 8.260943e-05 | 4.116362e-06 |
| G128-short | 44 | 8.184493e-05 | 6.089775e-06 |
| G160-long | 42 | 4.743669e-05 | 7.725973e-05 |
| G160-long | 43 | 4.761717e-05 | 5.03554e-05 |
| G160-long | 44 | 4.819599e-05 | 8.871966e-05 |
| G160-short | 42 | 8.181373e-05 | 4.016227e-06 |
| G160-short | 43 | 8.249621e-05 | 3.010115e-06 |
| G160-short | 44 | 8.18101e-05 | 5.022978e-07 |

NiBr2 long seed43/44已加入全部7条曲线、CI判断及比值分布；CrI3两配置×short/long×seed42/43/44共12项DTR全部完成。

[完成状态](completion.json)、[源文件核验](source-integrity.json)。
