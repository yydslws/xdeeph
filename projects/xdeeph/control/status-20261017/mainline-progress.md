# 主线实际执行状态

更新时间：2026-10-17T01:46:44.911580+08:00（Asia/Shanghai）。

baseline pilot 24906与学习pilot24907均成功；20结构最大能量误差 6.821e-13 eV，同子集J误差 5.121e-15。

全量已提交200个CPU数值任务（24909–25108），最终汇总25109。当前队列：{'PENDING': 139, 'RUNNING': 62}。只申请CPU、内存，无GPU；排除qdd10nb24a01g1，无并发限制。最终作业依赖所有全量任务afterany，缺失或失败将记incomplete，不会假定科学门槛通过。

基线实测338.72秒，峰值RSS4.98GiB、scratch0.84GiB；学习pilot152.59秒。推理/广义本征任务申请7651MiB、上限8003秒；拟合任务按训练规模核矩阵n²内存、n³时间保守外推，最终时限并非预计完成时间。MLP达到1000次迭代仍可能未收敛；保留原预注册上限和警告，不事后改网格。

提交记录：`experiments/onsite-shift-correction-20261017-v1/control/full-submission.json`及`submission-*.json`；实时结构进度位于`models/<model>/train`和`validation`，训练内选择在`learning/`。统计、审计归档验证后才删除本轮原始H；失败raw仅留节点scratch。Ni G96-long唯一审计样本沿用pilot结构486。

本轮报告`experiments/onsite-shift-correction-20261017-v1/report.md`尚无held-out科学结论；最终job将生成完整表格、2000次结构bootstrap及结束SHA256核验。任务2/3的最终文档均已交付。
