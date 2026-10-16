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

## 实现口径澄清（仍在首个 baseline pilot，无校正拟合/新科学评价结果）

- CrI3 主 J1 沿用旧报告 5–7 倍的 all_occupied（1–280带）窗口；113–280 价带作为补充单独保存，不替代主判据。旧文不同窗口的比值不能混用。两者均6×6 k网格、geometry固定截距OLS。NiBr2沿用109–288价带、4×4网格、Huber J13。
- 固定0.1 Å径向分箱（截至7.5 Å）作为距离壳层。磁性中心使用中心-近邻方向点积；非磁性卤素没有中心磁矩，因此对同壳层磁性近邻方向两两点积求和及平方和。成键组独立使用最近磁性邻居（最近距离+0.15 Å）的pair_cos均值及方向向量和的范数。
- 校正器训练/validation只使用相应模型既有train/validate split，不加入test。对CrI3按结构分组时保留用户原定的结构隔离；geometry标签仅用于原J的固定截距，不作为DFT或目标特征。
- 当前学习实现额外使用嵌套结构五折估计R²（外层评价，内层超参数/算法选择），全训练集五折最终选模型。资源以20结构学习pilot实测，加核矩阵n²内存与n³时间外推×1.5，不以未实测的“小模型很快”假设申请资源。
- CrI3 正式validation每个结构额外核对DFT及未校正all_occupied能量与旧同结构、同6×6网格结果至1e-8；不一致则任务失败，不进入校正效果结论。NiBr2 G96-long的唯一原始审计样本沿用本轮pilot结构486，正式validation不再为此模型保存第二个审计结构。
