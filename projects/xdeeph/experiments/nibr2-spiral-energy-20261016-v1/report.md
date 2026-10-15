# 结论

试点一致性检查通过，待完成代表性最大超胞资源实测后提交正式任务。

状态：pilot_checks_passed。CPU Slurm 作业 22657；没有使用 GPU、没有训练。

Br检查：原始验证结构103的正式预测与将全部Br磁矩置零的正式预测比较，使用全部Hamiltonian矩阵元的Frobenius相对差，阈值1e-12。
- NiBr2-G160-short：0，通过=True。
- NiBr2-B20-short：0，通过=True。
- NiBr2-G160-long：0，通过=True。
- NiBr2-B16-long：0，通过=True。

能量按占据32×Ni数条本征值之和、对k点平均、除以Ni数并乘1000，单位meV/Ni。一致性比较用同一12×12原胞网格的严格折叠；3×3、6×1、4×1分别为4×4、2×12、3×12。
- NiBr2-G160-short 检查1：差值 6.86850398779e-09 meV/Ni，通过=True。
- NiBr2-G160-short 检查2：差值 5.7858414948e-08 meV/Ni，通过=True。
- NiBr2-G160-short 检查3：差值 1.16415321827e-09 meV/Ni，通过=True。
- NiBr2-B20-short 检查1：差值 5.81378117204e-07 meV/Ni，通过=True。
- NiBr2-B20-short 检查2：差值 4.79631125927e-08 meV/Ni，通过=True。
- NiBr2-B20-short 检查3：差值 0 meV/Ni，通过=True。
- NiBr2-G160-long 检查1：差值 2.36206687987e-06 meV/Ni，通过=True。
- NiBr2-G160-long 检查2：差值 5.79399056733e-07 meV/Ni，通过=True。
- NiBr2-G160-long 检查3：差值 1.16415321827e-10 meV/Ni，通过=True。
- NiBr2-B16-long 检查1：差值 7.9550081864e-06 meV/Ni，通过=True。
- NiBr2-B16-long 检查2：差值 1.3520475477e-06 meV/Ni，通过=True。
- NiBr2-B16-long 检查3：差值 3.49245965481e-10 meV/Ni，通过=True。

如前置条件失败，未运行正式能量曲线、加密、螺旋面比较或J拟合；没有可报告的最低波矢、周期或J数值。没有DFT对照。训练数据分不开第一、第三近邻，任何螺旋外推均需注明这一限制。

耗时3667.4秒；进程树峰值内存6.384GiB；本地scratch峰值0.742GiB。只删除本任务生成的scratch。保护SHA256一致=True，文件数4796。HANDOFF未修改。
