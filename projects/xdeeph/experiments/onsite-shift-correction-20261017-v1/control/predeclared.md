# 预注册：onsite 标量平移校正（2026-10-17）

在生成本实验任何标签、拟合与评估结果之前固定。

- NiBr2：held-out validation 结构上 J13_model/J13_DFT >= 0.9，且全矩阵 MAE <= 未校正 MAE 的 1.05 倍，判为有效；两个条件必须同时满足。
- CrI3：held-out validation 上 (J1_model/J1_DFT - 1) 的超额部分消除至少 50%，判为有效。若原始超额非正，单独报告，不套用该判据。
- 同时报告 oracle（使用该结构 DFT onsite 平移）上限，oracle 不作为可部署模型。
- 模型：NiBr2 G96-long seeds42/43/44、G160-long、B16-long、B20-long；CrI3 G160-short/long、B16-short/long seed42。
- 所有训练、特征缩放、超参数、算法选择仅限既有 train split，按结构分组五折交叉验证；validation 仅最终评估。若原始 train/validation split 或标签不可得，不用 validation 训练，也不悄悄改为随机拆分。
- Ridge alpha=[1e-6,1e-4,1e-2,1,100]；RBF kernel ridge alpha=[1e-6,1e-4,1e-2,1], gamma=[0.01,0.1,1]；MLP hidden=(64,64), alpha=[1e-4,1e-2], max_iter=1000，seed=20261017。按 train 五折均方误差选择，每类均报告，最终算法按该分数选择。
- 特征组：7.5 Å 磁性近邻方向点积按距离壳层求和及平方和；卤素成键磁原子的 pair_cos / sum_norm；模型 onsite 不变量（trace、特征值、Frobenius norm）。只从输入及模型输出构造，不使用 DFT 特征。
- 消融：移除每组特征后重复训练内五折选择；报告 CV R²、held-out J、全矩阵 MAE、onsite gap。
- bootstrap：结构为单位，2000 次，seed=20261017，成对重采样 DFT/uncorrected/corrected/oracle，95% percentile CI；保持旧 J 定义及能带范围，禁止为改善比值换拟合口径。
- Pilot：NiBr2 G96-long seed42，20 结构；8 CPU/32 GiB/4h，CPU、N3 fp64、bs=1、float64 磁矩、complex128；未校正 J 与对应旧报告同样结构/拟合口径差 <=1e-8 才允许全量。无可比20结构旧拟合时，先逐结构能量一致并以旧全评估集合复现J，不把小样本J与全样本J直接比较。
- 全量按 pilot 实测内存、时间、scratch ×1.5 申请；Slurm 排除 qdd10nb24a01g1，不设数组并发上限。
- 开始/结束 SHA256 保护所有读取 checkpoint、图、split、旧实验结果；旧实验只读，不修改 DeepH，不训练 DeepH、不用 GPU、不更新 HANDOFF（由独立状态任务按用户要求更新）。
- /share 本实验新增累计占用上限20 GiB；原始 H 仅本实验产生者可在统计、保存可复核充分结果及删除日志后删除，每模型保留一个结构的全部原始扰动输出。空间不足等待。
- 任何 pilot 不一致、标签/输入不足、保护核验不一致均明确标记 incomplete，不能宣称通过。
