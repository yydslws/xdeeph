本轮确认可作为清理候选的空间约 **345.16 GiB**：直接可删 **124.18 GiB**，保留完整审计结构后可删 **220.98 GiB**；这是建议量，本轮实际删除为0。最稳妥的大项是NiBr2稳健交换和多曲线的非审计Hamiltonian输出，以及fp64机制实验的可重建输入图；分析行数已核对，当前未发现作业依赖，模型和生成来源还在。最大的v3老评测、其它未对上完整计划的实验，以及来源不明/有硬链接的副本，需要用户判断，本轮不计入可腾空间。

盘点日期：2026-10-12；结束检查时间（北京时间）：2026-10-12T19:12:29.530545+08:00。

扫描了 results/、experiments/、control/、tmp/ 下 **182 个实验/评测分组、1,730,854 个文件**，清单 **796 行**；至少1 GiB的所有分组均在 directory-sizes.csv 和 category-summary.csv 中。checkpoints/、runs/只用于核对原件。文件数/大小按现存普通文件统计，符号链接不重复追踪，不含目录自身的4KiB；硬链接不释放的部分已从建议量扣除，目录占用表本身是路径占用口径。

## 按可腾空间排序（前15项）

| 路径（相对项目） | 类别 | 可腾GiB | 保留审计GiB | 建议/理由 |
|---|---|---:|---:|---|
| `results/NiBr2/robust-implied-exchange-20261010-v1` | a 原始推理输出 | 86.22 | 0.28 | 保留一个审计样本后可删；计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动 |
| `results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | a 原始推理输出 | 81.55 | 72.15 | 保留一个审计样本后可删；计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动 |
| `experiments/fp64-mechanism-20261009` | b 输入图 | 50.03 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `experiments/fp64-mechanism-20261009` | a 原始推理输出 | 24.63 | 39.98 | 保留一个审计样本后可删；计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动 |
| `results/NiBr2/se-taylor-v1-fp64` | b 输入图 | 15.79 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `experiments/bs1-test-remeasure-20261010` | a 原始推理输出 | 14.29 | 0.08 | 保留一个审计样本后可删；计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动 |
| `experiments/bs1-test-remeasure-20261010/run-20261011` | a 原始推理输出 | 14.29 | 0.08 | 保留一个审计样本后可删；计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动 |
| `results/CrI3/se-taylor-v1-fp64` | b 输入图 | 13.86 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | b 输入图 | 6.86 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `results/NiBr2/robust-implied-exchange-20261010-v1` | b 输入图 | 6.27 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `results/summaries/checkpoint-learning-20261010-v1` | d 缓存和运行环境 | 4.89 | 0.00 | 可删；独立编译/Python缓存，无当前依赖 |
| `experiments/bs1-test-remeasure-20261010` | b 输入图 | 4.26 | 0.00 | 可删；源图、模型和脚本仍在，可CPU重建；重建源不在候选中 |
| `experiments/bs1-test-remeasure-20261010/run-20261011` | d 缓存和运行环境 | 1.68 | 0.00 | 可删；独立编译/Python缓存，无当前依赖 |
| `results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | d 缓存和运行环境 | 1.63 | 0.00 | 可删；独立编译/Python缓存，无当前依赖 |
| `results/CrI3/se-taylor-v1-fp64-x64in` | d 缓存和运行环境 | 0.97 | 0.00 | 可删；独立编译/Python缓存，无当前依赖 |

## 哪些必须保留

- 所有checkpoint原件、原始训练状态、训练配置、训练日志、dataset split、结果CSV/JSON/汇总/图、科研原始数据和文档均保留。CSV中的“c 可删”仅指经全量SHA256确认的重复params/states payload，绝不包括模型原件或配置。
- 候选不是整目录删除指令。a/b/d只针对 files.tsv.gz 中对应类别的文件；e/f、审计结构和依赖文件均保留。
- 本轮确认198个模型目录的params/states逐文件SHA256一致；它们不一定全部可删，当前作业依赖和重建源模型已排除。详见 model-copy-verification.json 和 model-sha256.csv。
- 模型硬链接中约 **4.83 GiB** 即使删副本路径也不释放空间，已经从总可腾空间扣除。

## 审计样本怎么算

- 多曲线：每个NiBr2模型保留结构265的三个Ni大圆，219个Hamiltonian文件；CrI3补充seed每模型保留一个结构的21个状态。共保留约72.15 GiB。
- fp64机制：scaling每模型保留一个结构在全部5个尺度下的105个状态；crossing只有结构256，1616个输出全部保留。a类共保留约39.98 GiB。
- 稳健交换：每模型保留一个完整结构的原始输出；bs1重测保留每模型一个test结构在原训练bs/bs1两种协议下的输出，校验模型也保留样本。
- audit-samples.json 给出所有保留文件路径。未核实审计完整的行不计入可腾空间。

## 当前作业依赖

- **19000/19002/19004–19014**：NiBr2两倍长训练与后续16 checkpoint评测。保留 experiments/nibr2-double-long-20261011-v1/ 全部；训练图与训练配置、checkpoints/或control/中源模型；results/summaries/basis-seeds-followup-20261010-v1/NiBr2/tasks.json 和其图/manifest；control/storage-slim-20261011/v2/ 代码；control/energy-validation-20261009-v1/runtime-deps/；tmp/smoke-g128-xlafix-20261005/runtime/；推理Python环境。
- **19449**：等19002的evaluation-models.json，读取两倍长训练保存的16个epoch、results/summaries/basis-seeds-followup-20261010-v1/mechanism/ 的参照数组、j-error-v2的bootstrap索引/分层定义/worker与metrics；这些目录和源checkpoint保留。
- **19612/19613/19602**：CrI3 5/10/20度CPU重测、bridge和最后汇总。保留36个selected best checkpoint、wide-pilot/inputs/下的manifest和图、它们指向的原始训练图、se-taylor-wide-v1/new-jax-cache/、旧wide统计/回执、basis-seeds-followup/CrI3/comparison/及provenance、源脚本和运行环境；结束报告还会重新读取preservation-check中列出的文件做哈希。
- 19595 已取消/部分子任务完成；19601 已不在当前队列且scontrol查不到，不能把它们旧编号当当前运行状态。新的实际入口为19612/19613；19602仍排队。结束快照没有新增作业编号。
- dependencies.csv列出具体路径及来源脚本/参数；scontrol-jobs.json、active-scripts.json、job-19602.sh保存检查证据。静态目录引用采用保守保留，不声称每个文件都被前向读取；未来用户执行清理前必须重查队列。

## 不确定项（不计入总可腾空间）

| 路径（相对项目） | 类别 | GiB | 原因 |
|---|---|---:|---|
| `experiments/v3-gated-evaluation-20261001` | b 输入图 | 277.52 | 存在硬链接；必须核对所有链接是否保留，否则删除该目录不一定释放空间；汇总包含unavailable/failed/pending/running，报告写解释受限；不能把42行当42项完成 |
| `results/NiBr2/energy-population-20261009-v1` | a 原始推理输出 | 28.31 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV [('sampled-pairs.csv', 1000), ('structures.csv', 120), ('train-all-190-pairs.csv', 190), ('G128-long-181-atom-concentration.csv', 27), ('G128-long-181-orbital-block-concentration.c |
| `experiments/v3-gated-evaluation-20261001` | a 原始推理输出 | 27.81 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；汇总包含unavailable/failed/pending/running，报告写解释受限；不能把42行当42项完成 |
| `results/CrI3/directional-response-v1` | a 原始推理输出 | 19.13 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV []；没有核实计划任务数与逐任务完成，不能认定完整 |
| `results/NiBr2/energy-validation-x64in-20261009-v1` | a 原始推理输出 | 18.16 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV [('amplitude-mae-correlations.csv', 12), ('curve-inference-platforms.csv', 12), ('curve-metrics.csv', 24), ('loss-mask-audit.csv', 48), ('validation-energy-vs-dft.csv', 96)]；没有核实计划 |
| `results/NiBr2/fp64-noise-validation-v1` | b 输入图 | 13.04 | 生成源/完整任务分析未逐项对上；不能仅凭.npz或graph目录名认定可再生成；报告未找到；汇总CSV [('batch-comparison.csv', 2), ('batch-mae.csv', 4), ('dtr-points.csv', 8), ('noise.csv', 12), ('spectra.csv', 148)]；没有核实计划任务数与逐任务完成，不能认定完整 |
| `results/NiBr2/dft-label-audit-20261009-v1` | a 原始推理输出 | 11.01 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV [('all-structures.csv', 500), ('magnetic-129-181-265.csv', 27), ('magnetic-config-vs-all300-training.csv', 900), ('DFT-outliers.csv', 14), ('band-energy-all500.csv', 500)]；没有核实计划任务 |
| `results/NiBr2/directional-response-v1` | a 原始推理输出 | 9.68 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV []；没有核实计划任务数与逐任务完成，不能认定完整 |
| `experiments/batch-dependence-20261010` | a 原始推理输出 | 8.75 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告存在且非空；汇总CSV [('T1-A.csv', 7), ('T1.csv', 14), ('T2.csv', 8), ('T3.csv', 20), ('T4.csv', 3)]；没有核实计划任务数与逐任务完成，不能认定完整 |
| `results/NiBr2/fp64-noise-validation-v1` | a 原始推理输出 | 8.18 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告未找到；汇总CSV [('batch-comparison.csv', 2), ('batch-mae.csv', 4), ('dtr-points.csv', 8), ('noise.csv', 12), ('spectra.csv', 148)]；没有核实计划任务数与逐任务完成，不能认定完整 |
| `results/CrI3/se-taylor-v1` | a 原始推理输出 | 7.99 | 未完整核实分析、审计覆盖或生成依赖；保持原始输出。；报告未找到；汇总CSV [('metrics-detail.csv', 36), ('results.csv', 1), ('zero-consistency.csv', 12), ('metrics-detail.csv', 48), ('results.csv', 1)]；没有核实计划任务数与逐任务完成，不能认定完整 |
| `experiments/a2-step-scaling` | b 输入图 | 7.69 | 生成源/完整任务分析未逐项对上；不能仅凭.npz或graph目录名认定可再生成；报告存在且非空；汇总CSV []；没有核实计划任务数与逐任务完成，不能认定完整 |

- **v3-gated-evaluation**：约308.10 GiB，其中输入图277.52 GiB、原始输出27.81 GiB；42行summary含failed/pending/running/unavailable，结果不完整，且有7个原checkpoint缺失。只能将具体完成模型另作进一步核验，不能整目录删。
- **CrI3 wide-pilot/jobs**：本次扫描没有原始hamiltonian_pred.h5可腾；约34.26 GiB输入图仍被新重测和最终保护核验依赖。以前的目录名/大小不能代替当前逐文件统计。
- **bs1两轮**：只确认3个可直接运行目标+2个校验的8个成功推理组和1472行逐结构结果；13个历史模型因架构不兼容未获MAE，失败模型副本/配置仍保留。
- 对没有完整计划或耗时回执的实验，明确写“不确定”，不靠文件扩展名猜测可删，也不把不存在的CPU估时凑成数字。

## 删后重新生成要多久

| 实验 | 原推理耗时证据 | 输入图生成 | 保留来源/脚本 |
|---|---|---|---|
| `results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | 原回执CPU每任务4线程，推理任务时间合计5.65小时；不含能谱分析；并行墙钟依资源而定 | CPU生成；原记录无独立生成计时，无法可靠估算 | `/share/lws/projects/xdeeph/control/reference-bootstrap-multicurve-20261009-v1/run_job.py`；精确源模型、图、回执见regeneration-checks.json |
| `results/NiBr2/robust-implied-exchange-20261010-v1` | 原回执CPU每任务4线程，推理任务时间合计2.51小时；不含能谱分析；并行墙钟依资源而定 | CPU生成；原记录无独立生成计时，无法可靠估算 | `/share/lws/projects/xdeeph/control/robust-implied-exchange-20261010-v1/run_data.py`；精确源模型、图、回执见regeneration-checks.json |
| `results/CrI3/se-taylor-v1-fp64` | 原任务运行时间合计4.07小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算 | `/share/lws/projects/xdeeph/code/evaluation/a3_fp64.py`；精确源模型、图、回执见regeneration-checks.json |
| `results/NiBr2/se-taylor-v1-fp64` | 原任务运行时间合计3.37小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算 | `/share/lws/projects/xdeeph/code/evaluation/a3_fp64.py`；精确源模型、图、回执见regeneration-checks.json |
| `results/CrI3/se-taylor-v1-fp64-x64in` | 原任务运行时间合计2.37小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算 | `/share/lws/projects/xdeeph/code/tools/fp64_x64in_followup.py`；精确源模型、图、回执见regeneration-checks.json |
| `experiments/fp64-mechanism-20261009` | 5个原GPU任务运行时间合计0.38小时（约23分钟）；不含准备/编译；CPU重跑无同协议计时，未知 | CPU准备，未单独计时；源图均在 | `/share/lws/projects/xdeeph/experiments/fp64-mechanism-20261009/inference.py`；精确源模型、图、回执见regeneration-checks.json |
| `experiments/bs1-test-remeasure-20261010` | 8个成功组GPU infer日志合计1.62小时；CPU未知 | CPU merge_graph；无独立计时 | `/share/lws/projects/xdeeph/experiments/bs1-test-remeasure-20261010/infer.py`；精确源模型、图、回执见regeneration-checks.json |
| `experiments/bs1-test-remeasure-20261010/run-20261011` | 8个成功组GPU infer日志合计1.60小时；CPU未知 | CPU merge_graph；无独立计时 | `/share/lws/projects/xdeeph/experiments/bs1-test-remeasure-20261010/run-20261011/infer.py`；精确源模型、图、回执见regeneration-checks.json |

这些数值是各任务运行时间相加，不等于并行墙钟；CPU任务每任务4线程，因此CPU核小时大约再乘4。GPU任务只报告原GPU耗时，CPU复现无同协议计时就写未知；重编译、复制、I/O和完整能谱分析会另加时间。输入图准备未单独计时，不把文件mtime差冒充运行耗时。

## 分析和引用证据

analysis-checks.json逐项保存计划数与CSV行数核验；evidence-csv.json保留所有扫描到的CSV行数/状态，references.json保存本实验报告和后续引用。最终completed-results优先于旧current-results快照。

- `results/NiBr2/reference-bootstrap-multicurve-20261009-v1`：完整。最终completed-results已补齐；current-results是14模型旧快照，保留两者文档；报告：`/share/lws/projects/xdeeph/results/NiBr2/reference-bootstrap-multicurve-20261009-v1/completed-results/results.md`。
- `results/NiBr2/robust-implied-exchange-20261010-v1`：完整。最终16模型已齐；还需保留拟合/eigenvalues数组，不能只保留summary；报告：`/share/lws/projects/xdeeph/results/NiBr2/robust-implied-exchange-20261010-v1/completed-results/results.md`。
- `experiments/fp64-mechanism-20261009`：完整。scaling/crossing报告和逐项统计已保留；crossing只测一个源结构，完整审计要求使这部分原始矩阵全保留；报告：`/share/lws/projects/xdeeph/experiments/fp64-mechanism-20261009/results.md`。
- `results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot`：完整。当前重测用旧统计和输入图，不使用旧HDF5；保留全部CSV/回执和受依赖图；报告：`/share/lws/projects/xdeeph/results/CrI3/dtr-seed-variance-20261010-v1/results.md`。
- `experiments/bs1-test-remeasure-20261010`：完整。仅3目标+2校验成功部分完整；13历史模型未测到，失败任务/模型配置不能称为可再生成成功结果；报告：`/share/lws/projects/xdeeph/experiments/bs1-test-remeasure-20261010/results.md`。
- `experiments/bs1-test-remeasure-20261010/run-20261011`：完整。仅3目标+2校验成功部分完整；13历史模型未测到，失败任务/模型配置不能称为可再生成成功结果；报告：`/share/lws/projects/xdeeph/experiments/bs1-test-remeasure-20261010/run-20261011/results.md`。
- `results/summaries/checkpoint-learning-20261010-v1`：完整。NiBr2 22个point有逐结构能量；CrI3 44个point汇总合计66；模型副本逐文件hash另查；报告：`/share/lws/projects/xdeeph/results/summaries/checkpoint-learning-20261010-v1/one-table.md`。
- `experiments/v3-gated-evaluation-20261001`：不完整/不确定。汇总包含unavailable/failed/pending/running，报告写解释受限；不能把42行当42项完成；报告：`/share/lws/projects/xdeeph/experiments/v3-gated-evaluation-20261001/results.md`。
- `results/CrI3/se-taylor-v1-fp64`：完整。逐run结果与正式汇总对应；不以只有文件存在代替完成；报告：`/share/lws/projects/xdeeph/results/summaries/se-taylor-v1-fp64/results.md`。
- `results/NiBr2/se-taylor-v1-fp64`：完整。逐run结果与正式汇总对应；不以只有文件存在代替完成；报告：`/share/lws/projects/xdeeph/results/summaries/se-taylor-v1-fp64/results.md`。
- `results/CrI3/se-taylor-v1-fp64-x64in`：完整。12正式模型，每模型4结构x3方向（2切向+1径向诊断）x4分区=48行；正式汇总仅8切向方向；额外CPU pilot另计；报告：`/share/lws/projects/xdeeph/results/summaries/se-taylor-v1-fp64-x64in/results.md`。

## 空间和执行记录

- /share 结束剩余 **394.39 GiB**，使用率98%；输出见df-end.txt。共享盘会随其他任务变化。
- 本轮只读CPU盘点/hash，以nice 19、ionice idle运行；没有调用推理、训练或sbatch，没有改动/停止任何作业，没有删除或移动文件。所有新增文件仅在本目录，HANDOFF未更新。
- 清单是本次盘点快照。扫描期间其它作业仍正常写入，因此活动目录大小可能继续增长；推荐可删项均排除了当前依赖。
- 原始盘点：files.tsv.gz；分组大小：directory-sizes.csv；六类组成：category-summary.csv；审阅入口：candidates.csv。
- candidate-files.tsv.gz给出逐文件候选（排除全部审计文件和不释放空间的硬链接）；共352,669个文件，字节总和与candidates.csv可腾量完全一致，未发现配置/日志/CSV/JSON/报告误入；验证见file-plan-validation.json。
