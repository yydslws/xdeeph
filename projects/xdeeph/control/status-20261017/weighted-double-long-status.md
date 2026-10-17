# 加权与两倍长训练状态补遗（2026-10-17）

两项既有训练及其评估均已完成；加权实验 results.md 中“两倍长训练尚未完成或没有最终结果”属于旧汇总时间点的缺失，现用独立已完成实验补齐。

| 实验 | 完成证据 | 已有物理评估 |
|---|---|---|
| onsite-weighted-retrain-20261013-v1 | control/train-completion.json done=true；训练终止661 epoch；control/final-completion.json done=true，11加权点及27基线点 | best J13/DFT=0.773766 [0.746197,0.804575]；整体MAE/原long=0.982391，未达J≥0.9门槛 |
| nibr2-double-long-20261011-v1 | control/summary-completion.json done=true，实际1322 epoch，15 checkpoint | results.md：末周期1246 J13/DFT=0.633887，MAE=2.91645e-5，DTR=0.000261131，末三点斜率0.000110993/epoch；仍停原long附近 |

“两倍长”是独立未加权实验，不应误称加权训练本身跑到了1322 epoch。末周期1246与实际训练结束1322是不同概念，best另有保留。直接复用各自既有评估链产物，不运行推理、本征值重解或新评估。独立两倍长实验原文件保持不变；已在加权实验 `results.md` 补充上述已有结论并标注旧文字的时间性。历史Slurm退出码因sacct数据库不可连接无法补证；科研完成判断依据上述持久完成记录及结果，而非队列中消失。

best点补充：`experiments/nibr2-double-long-20261011-v1/checkpoint-metrics.csv` 的 kind=best、epoch1322：J13/DFT=0.6313575630352286，validation MAE=2.888656e-5，DTR=0.00026161590037669115。
