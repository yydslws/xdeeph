尚无法判断 DFT LKAG J1 更接近价带口径还是全部占据带口径：现有 validation 共同参考集合没有通过预注册 FM/近 FM 门槛的结构。
尚无法判断新定义下模型 J/DFT 或 onsite oracle 的效果：材料 pilot 在输入门槛处停止，未计算材料 Jij。

实验状态：**incomplete / blocked_missing_FM_reference**；方法实现及小体系核对完成，材料计算未完成。

已在首个结构排序、材料计算前写入 `control/predeclared.md`。每材料预定4结构、按结构2000次bootstrap；本次通过参考门槛的结构为0，因此没有bootstrap置信区间。

参考态审计（四列magmom按flag、模长、theta°、phi°解读，再以float64还原单位向量）：

| 材料 | validation交集 | 最优结构 | 平均单位磁矩模 | 最大偏离角 | 门槛 |
|---|---:|---|---:|---:|---|
| NiBr2 | 100 | 129 | 0.669347 | 79.8456° | ≤15°，失败 |
| CrI3 | 196 | 16_9 | 0.823023 | 54.8857° | ≤15°，失败 |

这里按平均向量模排序；所有候选的平均模均小于 cos(15°)=0.965926，所以共同validation集合中不存在所有磁矩均在平均轴15°以内的参考态。完整选中四结构及轴在 `control/selection.json`，两材料实际入口返回码均为2，gate记录在 `pilot/<material>/gate.json`。最初开发时曾误把magmom四列当向量，已在任何材料H计算前纠正；最终审计只采用角度还原结果。

旧螺旋实验明确没有DFT螺旋对照，FM来自模型构造。把validation磁矩改成FM可得到模型预测，却不能得到对应DFT H；对已有非共线DFT H作全局旋转或扔掉自旋非对角块也不能把它变成FM自洽参考。没有运行DFT。

主表：LKAG按 E=−Σ有序对 Jij ei·ej，单位meV；每项应为均值[95%区间]。NA表示没有数值，不是0。旧比值直接引用两轮onsite实验，结构集合与本次预定4结构不同。

| 材料/来源 | LKAG J1 [95%] | J2 [95%] | J3 [95%] | J1+J3 [95%] | LKAG/DFT | 旧价带 J/DFT | 旧全部占据 J/DFT |
|---|---|---|---|---|---|---:|---:|
| NiBr2 DFT | NA | NA | NA | NA | NA | 1 | NA |
| NiBr2-G96-long | NA | NA | NA | NA | NA | 0.734818 | NA（旧实验未报） |
| NiBr2-G96-long-seed43 | NA | NA | NA | NA | NA | 0.535983 | NA（旧实验未报） |
| NiBr2-G96-long-seed44 | NA | NA | NA | NA | NA | 0.658160 | NA（旧实验未报） |
| NiBr2-G160-long | NA | NA | NA | NA | NA | 0.714012 | NA（旧实验未报） |
| NiBr2-B16-long | NA | NA | NA | NA | NA | 0.723749 | NA（旧实验未报） |
| NiBr2-B20-long | NA | NA | NA | NA | NA | 0.684871 | NA（旧实验未报） |
| CrI3 DFT | NA | NA | NA | — | NA | 1 | 1 |
| CrI3-G160-short-seed42 | NA | NA | NA | — | NA | 15.821918 | 5.980985 |
| CrI3-B16-short-seed42 | NA | NA | NA | — | NA | 20.074915 | 7.179755 |
| CrI3-G160-long-seed42 | NA | NA | NA | — | NA | 13.019260 | 5.323719 |
| CrI3-B16-long-seed42 | NA | NA | NA | — | NA | 20.414128 | 7.503553 |

NiBr2旧值为J13而非独立J1，价带109–288、100个validation结构；CrI3旧值为196个validation结构、几何固定截距J1，价带113–280/全部1–280。CrI3旧价带的比值区间存在DFT分母跨零，点估计不能单独用作稳定物理倍率。旧392个validate+test口径中约24.6/5.38 meV与本轮196个validation旧表22.48167/4.67324 meV也不能混用。

计数约定：本实现J是有序对系数。CrI3旧J按无序键、单位方向定义；未来与24.6/5.38 meV比较须用2×本实现J，或统一改用无序键。NiBr2旧口径还含磁矩模平方，不可直接比较绝对数值；同一定义内模型/DFT比值不受常数转换影响。未进行任何“接近哪一窗口”的判定。

方法与验证：`control/lkag.py` 实现非正交G、全局自旋旋转及对角投影、磁性原子全部轨道Δ、带周期位移的实空间Green函数和上半椭圆积分；`control/pilot.py` 实现DFT/模型/oracle共用入口及k/围道自适应检查。材料路径未运行，周期壳层、实际材料收敛与SOC投影误差仍待验证，不声称已达到<1%。SOC仅报告共线投影近似，完整非共线交换张量未实现。

CPU Slurm作业27615（未申请GPU），正交双站点单磁矩旋转：J=28.8461538462 meV；θ=0.01/0.005/0.0025的能带和有限差分均通过1%。非正交双站点：精确留数J=15.4532967033 meV，128点围道相对误差3.07e−12，混合有限差分最大相对误差1.38e−6；详见 `method-checks.json`。这只是方法符号和数量级核对，不替代材料收敛。

TB2J：项目Python import检查未安装；本地 `/share/lws/cache`、`/share/lws/environments` 文件名检查未找到TB2J wheel。因此未作TB2J交叉核对，未联网安装或更改环境。

NiBr2：在有FM H(R)的前提下，保留周期位移标签的k空间LKAG可分开J1/J3；不必从3×3磁构型回归分摊。当前缺少DFT FM输入，尚不能回答螺旋外推的数值问题。非周期磁无序超胞不得当作已有原胞数据折叠。

恢复所需：每材料至少4个validation几何的FM/≤15°近FM DFT H(R)、同几何S(R)、元素/轨道/晶格/坐标/磁矩元数据及能量单位；对应模型在完全同一磁构型CPU/fp64推理。收到前保持材料表NA；不得用模型FM代替DFT，也不得在当前“不运行DFT”约束下补算。

onsite旧线收口见 `closeout.md`，只汇总两轮既有结果。
