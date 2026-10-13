# 单精度与谱平台核查

CPU 作业 **22067** 已完成（4 核、16G，无 GPU，耗时 1分41秒，ExitCode=0）。只读已有结果，没有推理；2880 个输入 NPZ 的大小和修改时间保持不变，SHA256 已记录。全部新文件在本 precision-check 目录；调度器自动重定向到公共 slurm 目录的本作业日志已移回这里。

1. **未发现跳跃输出的 float32 精确量化。** 8 个模型、0/90/180 度、所有所存完整块：跳跃和 onsite 的**非零分量** float32→float64 精确相等比例全部为 **0%**。包含零值时，onsite 为 **1.785714%**；含转动原子的跳跃为 **0%**；不含转动原子的跳跃，CrI3 为 **0%**，NiBr2 为 **1.182363%**。这些相等项全部是零。最大相对差为约 **5.70e-8–5.96e-8**，是将一般 double 数值重新舍入到 float32 的正常结果，不能用它证明原输出曾是 float32。按模型、边类型、壳层、实虚部及逐块统计均已保存。

2. **不符合普遍的“平台 ≈ 本分量大小 × 6e-8”。** 含转动原子的第1壳层，第20–40阶平台/平均绝对值比值的中位数为参考线的 **23.5–314.9 倍**，不同模型差异明显。所有含转动原子边合并后，模型中位数为 **8.9–1069.9 倍**；其他边为 **2.0–113.8 倍**。onsite 比值约 **1.9e-16–1.7e-15**。部分点随大小增长，但不集中在指定参考线附近。独立舍入噪声的 FFT 幅度还有约0.088的归一化抑制，不能把单点舍入上限直接等同于谐波幅度。小虚部分量也可能继承较大中间量的误差，因此本检查不排除任何低精度中间计算。

3. **没有确认出现单精度的步骤。** 两个允许读取的实验均已无原始 hamiltonian_pred.h5。原实验 workflow.py:141 明确检查共同的 entries 数据集为 **complex128**，再无类型转换地提取跳跃及 onsite；旧 onsite workflow.py:160 也检查 complex128。stats-only 入口默认使用 fp64；compact() 中唯一相关分支是把 complex64 提升为 complex128，本实验没有调用该分支。输出 wrapper 只加无损 LZF 压缩。已检查的外部链路没有 float32/complex64 降精度。若仍考虑内部中间量低精度，结论只能是**“推测在模型内部”**，未验证；本次没有访问或修改加密部分。complex128 最终输出不排除中间低精度，但本结果没有提供其正面证据。

4. **相同量级的随机误差可以产生相近能量尾部，但不能确认单精度解释。** 用所存跳跃平台标定独立分量噪声，随机占据投影器一阶估计并外推全部1026条跳跃边，第20–40阶标定得到能量尾部约 **0.18–1.24 μeV**（四模型、k点相关性情景）；实际第20–40阶为 **0.109–0.307 μeV**。如果改用更靠后的第120–179阶跳跃谱标定，估计为 **0.030–0.198 μeV**，实际能量尾部为 **0.016–0.084 μeV**。因此能量谱并非全程停在0.1–1 μeV的平台。估计与实测有数量级重叠，但缺少完整 H、S、本征矢，且未保存的远边需假设与采样边同分布；这不是严格逐块加噪重算，不能证明噪声来源或排除真实响应。

5. **22035 已取消。** 取消前已核实 squeue 名称 hopping-bands-analysis，scontrol 路径为本实验 control/analysis.sbatch；只取消这一个。最终 scontrol 确认为 CANCELLED，证据保存在 cancel-22035.txt。

详细方法与限制见 [methods.md](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/methods.md)。原始表：precision-by-block.csv、precision-by-shell.csv、matrix-elements.csv、platform-by-shell.csv、model-summary.csv、energy-noise-estimate.csv。源代码行号与 SHA256 见 code-dtype-audit.json。

## 各模型散点图

每张图依次为 onsite、含转动原子边、不含转动原子边；颜色区分壳层，实虚部分量均包含，虚线为大小×6e-8。

![CrI3 G160 short](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/CrI3-G160-short-seed42-scatter.png)
![CrI3 B16 short](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/CrI3-B16-short-seed42-scatter.png)
![CrI3 G160 long](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/CrI3-G160-long-seed42-scatter.png)
![CrI3 B16 long](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/CrI3-B16-long-seed42-scatter.png)
![NiBr2 G160 short](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/NiBr2-G160-short-scatter.png)
![NiBr2 B20 short](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/NiBr2-B20-short-scatter.png)
![NiBr2 G160 long](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/NiBr2-G160-long-scatter.png)
![NiBr2 B16 long](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/NiBr2-B16-long-scatter.png)
