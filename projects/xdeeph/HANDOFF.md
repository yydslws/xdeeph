# xDeepH 当前状态（2026-11-05）

- 现行主线：在位能级误差的拟合、训练/验证一致性及其对带能量J的影响，入口为[train-vs-val](experiments/onsite-shift-train-vs-val-20261027-v1/report.md)与[图傅里叶分解](experiments/onsite-shift-graph-fourier-20261031-v1/report.md)；不据本文自动启动新作业。
- 现行光滑性主指标：[360点旋转傅里叶分解](methods/fourier_smoothness/CURRENT.md)，分别看onsite、跳跃项第9阶以上RMS及能量第3阶以上/低阶RMS；图空间Fourier与旋转谐波不可混同。
- DTR为[次要质量指标](results/summaries/dtr-conclusion-20261017/conclusion.md)，不替代物理精度；Hamiltonian MAE与[J的不同定义](results/summaries/exchange-j-conclusion-20261017/conclusion.md)分开报告。
- 最近关键结论：NiBr2六模型训练/验证12项中7项均匀打折、5项混合；G96-long42训练仅修q=0补回88.53%的J缺口；CrI3局域主导，配体/逐壳J部分缺项见原报告，不推断缺失数值。
- 可部署onsite校正[仅1/10模型通过](experiments/onsite-shift-correction-20261017-v1/report.md)，不能宣称全模型有效；[train-vs-val](experiments/onsite-shift-train-vs-val-20261027-v1/report.md)将NiBr2六模型判为拟合或表达能力问题，CrI3为混合。
- 光滑性范围：五位置onsite高阶最多为验证误差0.601%，hopping最高5.522%；“约5%”不是上界，不能由onsite推广能量或作可靠基函数排名，见[robustness](experiments/smoothness-robustness-20261014-v1/figure-notes.md)。
- [基组比较](experiments/basis-size-comparison-20260929/results.md)24/24已完成，无普遍单调规律，不再作为当前实验。
- 已关闭：权重空间探索本轮**按判据关闭**，以下四项是各自结果的归档，不构成续跑计划。
- [weight-interpolation](experiments/weight-interpolation-20261104-v1/report.md)：路径A/B均有明显能垒，B=29.0598/5916.76。
- [weight-interpolation-radius](experiments/weight-interpolation-radius-20261104-v1/report.md)：离散采样r*=0.0404217843，有方向依赖，不是权重加减安全保证。
- [finetune-drift-calibration](experiments/finetune-drift-calibration-20261104-v1/report.md)：12组合漂移均小于4.04%，只标定微调移动量，不证明任务向量有效。
- [synthetic-shift-task-vector](experiments/synthetic-shift-task-vector-20261104-v1/report.md)：第1关负面，第2关未执行。
- [module-swap-dtr](experiments/module-swap-dtr-20261105-v1/report.md)：用户仅保留技术试跑，完整端点与模块评估已取消，实验中止、无正负结论，不自动续跑。
- SWA、frozen-vs-full等报告尚无完整判读的记录仍为待确认，不据旧“已提交”认定已完成；本页不作队列实时快照。
- [module-swap-fourier-pilot](experiments/module-swap-fourier-pilot-20261105-v1/report.md)：历史E3逐值复现；178/534/1246端点E3=0.004732/0.016465/0.026953，按规则选534，四粗组替换作业31755运行中，试点不作正负判定。
- 全部实验及其状态见[experiments/INDEX.md](experiments/INDEX.md)；被取代/中止目录仅新增STATUS.md，原报告及科研数据保留。
- 原长索引与历史状态全文见[HANDOFF-archive.md](HANDOFF-archive.md)，归档中的“当前/正式”不再作为现行入口。
