# 2026-10-17 状态报告

最后队列核对：2026-10-17T17:24:33+08:00（Asia/Shanghai）。本次仅只读查询及写文档/跟踪元数据，未提交或修改计算作业，未运行新推理或物理评估。

| 当前作业状态 | 数量 | 所属实验 |
|---|---:|---|
| RUNNING | 0 | 无 |
| PENDING | 0 | 无 |

`squeue -u lws -r` 成功且为空；`sacct` 命令存在但数据库不可连接，历史离队作业保持UNKNOWN。原始输出：`squeue-refresh-final.txt`、`sacct-refresh.txt`。

加权训练已完成661 epoch，best J13/DFT=0.773766 [0.746197,0.804575]、全矩阵MAE/原long=0.982391，未过J≥0.9门槛。原文提到的“两倍长”是独立未加权 `nibr2-double-long-20261011-v1`，已完成1322 epoch及15 checkpoint评估；best J13/DFT=0.631358、validation MAE=2.888656e-5，J仍停原long附近。已用已有评估链产物补入 `experiments/onsite-weighted-retrain-20261013-v1/results.md`；完成证据与末周期/best区分见 `weighted-double-long-status.md`。

文档交付：

- `results/summaries/dtr-conclusion-20261017/conclusion.md`：7项证据、来源路径及数字；DTR作为次要质量指标，不作为物理精度的替代；高阶起伏约5%，实测最高5.522%。未改这些实验原文件。
- `HANDOFF.md`：10-17当前状态、10-10至10-16全部34个实验一句话结论及路径；10-06历史原文逐字保留；当前主线为onsite平移校正，已有full校正1/10模型通过的报告。
- `control/jobs/experiment-index-20261017.md`：504个实验/作业登记；10-11至10-17现有control提交回执已进入 `control/evaluations/experiment-receipts-20261017/` 跟踪源，保留原路径/JSON pointer，排除test-only。登记清单：`registered-sources-refresh.json`。
- `control/jobs/current.md` / `current.csv`：本次完整快照6353行，所有登记的已知数组元素均被覆盖（含步长展开）。既有自动刷新代码仍有500行截断，后续刷新可能覆盖完整快照；本次遵守仅文档范围未改代码，完整登记索引及跟踪源独立保留。

核验：7组DTR实验原文、392份提交源与跟踪代码hash未变，HANDOFF历史及34实验路径检查通过。主线report.md在核验期间观察到其他工作更新，本次未写该文件。证据：`refresh-preservation-check.json`。
