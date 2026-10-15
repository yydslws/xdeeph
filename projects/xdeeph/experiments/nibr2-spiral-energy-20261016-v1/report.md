# 结论

CalledProcessError(1, ['/share/lws/environments/deeph-xlafix/bin/python', '-B', '/share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1/control/runner.py', '/tmp/nibr2-spiral-22655-rfo7evw3/NiBr2-G160-short-padding-C16/config.toml', '/tmp/nibr2-spiral-22655-rfo7evw3/NiBr2-G160-short-padding-C16/runtime.json', '/tmp/nibr2-spiral-22655-rfo7evw3/NiBr2-G160-short-padding-C16/options.json'])

状态：failed。CPU Slurm 作业 22655；没有使用 GPU、没有训练。

Br检查：原始验证结构103的正式预测与将全部Br磁矩置零的正式预测比较，使用全部Hamiltonian矩阵元的Frobenius相对差，阈值1e-12。
- NiBr2-G160-short：0，通过=True。

能量按占据32×Ni数条本征值之和、对k点平均、除以Ni数并乘1000，单位meV/Ni。一致性比较用同一12×12原胞网格的严格折叠；3×3、6×1、4×1分别为4×4、2×12、3×12。

如前置条件失败，未运行正式能量曲线、加密、螺旋面比较或J拟合；没有可报告的最低波矢、周期或J数值。没有DFT对照。训练数据分不开第一、第三近邻，任何螺旋外推均需注明这一限制。

耗时296.9秒；进程树峰值内存4.702GiB；本地scratch峰值0.385GiB。只删除本任务生成的scratch。保护SHA256一致=True，文件数4796。HANDOFF未修改。
