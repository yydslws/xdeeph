# xDeepH

科研入口更新：2026-11-05。先读工作区与项目的 AGENTS.md，再读[当前状态](HANDOFF.md)及[完整实验索引](experiments/INDEX.md)。索引标注现行、已结论、被取代和中止；原实验报告中的“current / official / 正式”须按其历史日期理解。

## 当前研究与指标

研究主线是在位能级误差如何影响 Hamiltonian、带能量交换 J 及磁响应，当前机制入口为[训练/验证对照](experiments/onsite-shift-train-vs-val-20261027-v1/report.md)和[在位图傅里叶分解](experiments/onsite-shift-graph-fourier-20261031-v1/report.md)。后者的图空间模态与磁矩旋转曲线的傅里叶阶数是不同对象。

光滑性主指标为[360点旋转曲线傅里叶分解](methods/fourier_smoothness/CURRENT.md)，分别看 onsite、跳跃项及可计算的能带能量高阶起伏。DTR 为[次要质量指标](results/summaries/dtr-conclusion-20261017/conclusion.md)，[历史DTR定义](methods/directional_smoothness/CURRENT.md)保留以便复现；较小DTR不保证物理精度。

准确性、光滑性与交换 J 分开报告；J 必须注明能带窗口、参考态和定义，见[三定义结论](results/summaries/exchange-j-conclusion-20261017/conclusion.md)。没有通用的“MAE≤1.20×最优”准入规则，各实验使用其预声明判据。单个结构的平滑响应不代表全模型或真实物理正确。

## 已完成与已关闭

[Basis Size Comparison](experiments/basis-size-comparison-20260929/results.md)已于2026-10-06完成24/24，不再是当前实验。范围为CrI3/NiBr2、Gaussian 96/128/160与Bessel 12/16/20、short/long分组；Gaussian配置basis_num=0表示有效128。没有普遍单调基组规律；历史MAE/DTR Pareto描述不能替代当前物理结论，也不授权继续训练。

权重空间探索本轮按判据关闭：两项[插值](experiments/weight-interpolation-20261104-v1/report.md)/[半径](experiments/weight-interpolation-radius-20261104-v1/report.md)、[漂移标定](experiments/finetune-drift-calibration-20261104-v1/report.md)和[任务向量](experiments/synthetic-shift-task-vector-20261104-v1/report.md)各自结论见报告；半径不是权重加减安全保证。模块替换DTR已按用户要求仅保留试跑，完整评估中止，不自动续跑。

## 文件与结果入口

|入口|内容|
|---|---|
|[HANDOFF](HANDOFF.md)|精简当前状态；[归档](HANDOFF-archive.md)保留原长索引及历史文本|
|[experiments/INDEX.md](experiments/INDEX.md)|全部实验目录、主题、结论来源、状态和取代关系|
|[methods/fourier_smoothness/CURRENT.md](methods/fourier_smoothness/CURRENT.md)|当前360点光滑性方法|
|[results](results/README.md)、[summaries](results/summaries/README.md)|逐模型结果及汇总；缺失值不可当作零|
|[code](code/README.md)|代码、评估和历史兼容入口|
|[datasets](datasets/README.md)|数据位置与split说明|
|[模型索引](control/mappings/models.json)|模型身份、存放路径及可用性记录|

保存模型路径为 checkpoints/<material>/<run_id>/model，训练输出保留在 runs/；新实验也可能在其独立目录保存派生模型，须看各自provenance。路径记录不等同已完成核验或现行推荐。

配置、checkpoint、params/states、split、训练日志、原始数据及现有绝对路径均受保护。历史脚本与目录保留用于作业依赖及复现；tmp或cache名称不表示可删除。GitHub同步范围见[同步说明](control/github-sync/README.md)，大模型与原始科研数据留在服务器。
