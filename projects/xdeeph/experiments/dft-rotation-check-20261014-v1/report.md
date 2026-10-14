# DFT rotation preparation: NiBr2 111 / atom 0

在当前 shell 使用 `/share/lws/environments/deeph-xlafix/bin/python`（scan.sbatch 指定），CPU 单进程、数值线程数 1；未提交 Slurm 作业、未运行 DFT、未修改 HANDOFF。所有新文件仅写本实验目录。

原始输入未找到，故跳过任务三：没有生成 OpenMX 输入，也没有执行模板 diff；0 度输入的复现条件尚不能核验。原始泛函、基组、截断能、k 点、U、自旋轨道耦合、磁矩约束的原文值均未知，不能填写或从模型配置推断。原始输入自旋/轨道角度及约束开关也无法核验。详情见 source-inventory.md。

结构 111 属于验证集。三项检查全部通过，详见 checks.json。磁矩四列保持训练图语义：magnetic flag、magnitude μB、polar theta degrees、azimuth phi degrees；magmom/ 的 CSV 另加 0-based 原子号、元素 Z 和笛卡尔 mx/my/mz。磁性标记为 0 的 Br 仍保留原有非零磁矩，不归零。

磁矩角度定义在笛卡尔 xyz：极角从 +z 测量，方位角在 xy 平面从 +x 朝 +y 测量。不是相对晶格的球坐标。晶格 a 轴仅用于定义垂直于原始方向 u 的切向 t；旋转为 m(α)=|m|[u cosα+t sinα]。directions.csv 的 angle_deg 是路径参数 α，不是磁矩极角。0 度保持原图的方位角表示，其余点由原代码 atan2 给出；相差 360 度的方位角等价。

## 现有模型结果

以下逐度 CSV 已覆盖 0,30,...,330 度，按 angle_deg 取行：

- `/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/NiBr2-B16-long-energy-curve.csv`：360 行，12 个选定角度均存在。
- `/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/NiBr2-B20-short-energy-curve.csv`：360 行，12 个选定角度均存在。
- `/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/NiBr2-G160-long-energy-curve.csv`：360 行，12 个选定角度均存在。
- `/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/NiBr2-G160-short-energy-curve.csv`：360 行，12 个选定角度均存在。

这里 band_energy_eV 是同一 4×4×1 的 16 个分数 k 点 (i/4,j/4,0)，占据价带 109–288（180 态）的本征能量和再对 k 求平均；不是 DFT 自洽总能量。所有占据带 1–288 的和是另一指标，不可混用。centered_band_energy_microeV 使用原来的 360 点均值；以后 12 点比较应明确并统一去均值规则。

Onsite 原存档由 `/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/control/onsite-reference.json` 索引。本实验 model-onsite-references.csv 明确列出 4 个 NiBr2 模型 × 12 个角度的绝对路径及存在性（均为 smoothness-figure/tasks/ 下 `111__direction-XXX.npz`）。NPZ 的 onsite 是原子 0 的完整自旋块，unit 字段写 meV；但 hopping/bands workflow 将其与标为 eV 的块直接比较、没有乘除 1000。这存在单位标记不一致，后续需核实原始输出单位及转换记录，不能仅凭该字段自动缩放。原文件只读。

## DFT 后续格式与比较（本次仅说明）

已找到的来源配置只说明原始数据采用 DeepH-pack、含 MAGCAR，训练图类型为 HSwithM；没有找到 OpenMX→DeepH 的原始预处理配置或命令。因此无法给出经过来源核验的转换命令，后续首先需要补回结构 111 原始输入和预处理记录；不得直接套用默认泛函、基组、轨道顺序或单位。

未来需保留每个角度的 .scfout 和自洽输出，用经核实的同一预处理流程输出 hamiltonians.h5、overlaps.h5 及几何/元素/轨道元数据、MAGCAR，然后转换为与现有 HSwithM 图一致的 Hamiltonian/overlap block 表示。逐块匹配 edge_key=(Rx,Ry,Rz,i,j)、同一原子顺序、晶格/位置、Ni [0,0,0,1,1,2] 与 Br [0,0,0,1,1,2,2] 的轨道顺序（每原子空间轨道数 14/19）；不可只按文件枚举顺序比较。需要核实 i,j 的 0-based/1-based 转换、球谐基变换、全局自旋基、复数共轭及能量单位。这些要求来自现有图/解码代码，不构成已找到的历史预处理流程。

模型矩阵的比较格式可使用现有预测 HDF5 布局 atom_pairs、chunk_boundaries、chunk_shapes、entries（complex128, eV），或按同一 edge_key 的等价复数块。自旋块按 (spin_i,orbital_i,spin_j,orbital_j) 解释；原子 0 onsite 为 28×28。逐矩阵元同时区分 shape_mask（物理元素）与训练 mask，不丢弃自旋非对角块。重算 0 度须先对原始图标签和 S 作复现验证，再比较模型。

逐能带使用同一 H(R)、S(R)、Bloch 相位及全局自旋/轨道约定，在上述 16 个 k 点求广义本征问题 H(k)c=εS(k)c。现有代码参考 `/share/lws/projects/xdeeph/code/evaluation/physical_consistency.py` 与 `/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/analyze_energy.py`（geometry/eigens），输出每角度的 eigenvalues[16,936]、k_fractional、angle_deg、单位 eV；按同一升序带号比较，明确是否作统一能量参考平移。复用训练图的 S 与使用每角度 DFT S 是不同协议，必须明确选择；不应未经检查混用。能量曲线按 hopping/bands workflow 的 ev[:,108:288].sum(1).mean() 计算。DFT 总能量不能直接与该曲线相减。

本次 graph_build 临时图逐点写到本实验 tmp/，读回 magmom 后仅删除此次生成文件及其空父目录。开始/结束 SHA256 见 preservation-check.json。
