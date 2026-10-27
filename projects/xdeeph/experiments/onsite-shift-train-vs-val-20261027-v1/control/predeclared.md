# 2026-10-27 开跑前冻结规则
模型：NiBr2 G96-long seed42/43/44、G160-long、B16-long、B20-long；CrI3 G160-long seed42。仅正式checkpoint，bs1/fp64；Ni/Cr磁矩使用各模型split训练范围截断并记录。
逐结构逐磁性原子d onsite自旋标量沿对应空间overlap投影 Re〈S,h0〉/〈S,S〉（Ni d的S为单位阵，等于trace/10）；CrI3另报I p。DFT为x，模型为y，含截距OLS，报告斜率、R²、残差RMS。CrI3分别在train/validate内逐几何组逐原子/类别去均值，然后回归。2000次按结构配对bootstrap，seed=20261027，重采样Cr时重新去组均值。区间为2.5/97.5百分位；同时给磁性原子完整onsite自旋相关误差MAE及d子块MAE，绝对复数模，结构平均。
训练斜率≤0.8：拟合或表达能力问题；训练≥0.9且验证≤0.8：泛化问题；其余：混合。按主磁性d列判读，不用区间改变阈值。所有模型逐一判读，不擅自合并成一个结论。
原始Hamiltonian只生成于独立节点scratch，保留每模型首个训练结构完整输出审计样本，确认非空compact统计并校验后才清理本任务scratch。既有持久数据只读。
