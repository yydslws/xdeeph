重新量到约 **1.074 TiB（1099.95 GiB）**、**1,928,461 个文件路径**，主要是输入图 520.9 GiB、原始推理输出 320.2 GiB、checkpoint原件和训练状态 91.2 GiB、分析结果 68.2 GiB。目前确认直接可腾 **124.35 GiB / 339,565 个文件**，保留完整审计结构后可腾 **0.00 GiB / 0 个文件**；最稳妥的是已核实可重建的 fp64 扰动输入图和不用的独立编译缓存。

老 v3 评测、未对齐任务计划的原始输出、来源不明的共享缓存需要用户判断；原件缺失、正式模型、运行环境和当前作业依赖均不列入可删。

盘点：2026-10-16T14:41:53+08:00。扫描期间作业正常运行，活动目录不是冻结快照。

硬链接去重后约 **828.56 GiB**；路径口径多出的 **271.39 GiB** 不能再次当作清理收益。普通文件计数，不跟随符号链接，不含目录自身元数据、回收站或本次新建盘点目录；不是 JuiceFS 后端压缩/副本计费量。

类别 | 路径占用 GiB | 文件路径数 | 按 inode 去重 GiB
---|---:|---:|---:
b 输入图 | 520.91 | 359 | 258.68
a 原始推理输出 | 320.19 | 23,408 | 320.19
f checkpoint原件和训练状态 | 91.18 | 17,940 | 86.88
g 分析结果 | 68.20 | 101,576 | 68.20
c 模型副本 | 35.93 | 8,402 | 31.10
d 缓存 | 31.59 | 1,573,082 | 31.59
e 运行环境 | 25.32 | 45,360 | 25.32
h 其它 | 6.63 | 158,334 | 6.59

按可腾空间排序，前 15 项（项目内路径相对项目根目录；表中数字已扣除审计和全部硬链接）：

路径 | 类别 | 可腾 GiB | 文件数 | 理由
---|---|---:|---:|---
`experiments/fp64-mechanism-20261009` | b 输入图 | 50.03 | 5 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`results/NiBr2/se-taylor-v1-fp64` | b 输入图 | 15.79 | 12 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`results/CrI3/se-taylor-v1-fp64` | b 输入图 | 13.86 | 12 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | b 输入图 | 6.86 | 1 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`results/NiBr2/robust-implied-exchange-20261010-v1` | b 输入图 | 6.27 | 1 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`results/summaries/checkpoint-learning-20261010-v1` | d 缓存 | 4.89 | 171,960 | 独立JAX编译/Python字节码缓存
`experiments/bs1-test-remeasure-20261010` | b 输入图 | 4.26 | 2 | 分析与计划已复核，扰动图可由保留的源图/模型/脚本重建
`experiments/bs1-test-remeasure-20261010/run-20261011` | d 缓存 | 1.68 | 64,894 | 独立JAX编译/Python字节码缓存
`results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | d 缓存 | 1.63 | 54,690 | 独立JAX编译/Python字节码缓存
`results/CrI3/se-taylor-v1-fp64-x64in` | d 缓存 | 0.97 | 2,270 | 独立JAX编译/Python字节码缓存
`results/NiBr2/robust-implied-exchange-20261010-v1` | d 缓存 | 0.94 | 32,519 | 独立JAX编译/Python字节码缓存
`experiments/fp64-mechanism-20261009` | d 缓存 | 0.89 | 2,501 | 独立JAX编译/Python字节码缓存
`results/CrI3/se-taylor-v1-fp64` | d 缓存 | 0.83 | 1,958 | 独立JAX编译/Python字节码缓存
`results/NiBr2/se-taylor-v1-fp64` | d 缓存 | 0.82 | 2,412 | 独立JAX编译/Python字节码缓存
`tmp/runtime-models/NiBr2/trajectory-nibr2-gaussian-128-20261007-model` | c 模型副本 | 0.70 | 145 | 本轮SHA256确认模型payload完全相同

按可腾文件数排序，前 10 项：

路径 | 类别 | 可腾 GiB | 文件数
---|---|---:|---:
`results/summaries/checkpoint-learning-20261010-v1` | d 缓存 | 4.89 | 171,960
`experiments/bs1-test-remeasure-20261010/run-20261011` | d 缓存 | 1.68 | 64,894
`results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | d 缓存 | 1.63 | 54,690
`results/NiBr2/robust-implied-exchange-20261010-v1` | d 缓存 | 0.94 | 32,519
`experiments/fp64-mechanism-20261009` | d 缓存 | 0.89 | 2,501
`experiments/bs1-test-remeasure-20261010` | d 缓存 | 0.17 | 2,446
`results/NiBr2/se-taylor-v1-fp64` | d 缓存 | 0.82 | 2,412
`results/CrI3/se-taylor-v1-fp64-x64in` | d 缓存 | 0.97 | 2,270
`results/CrI3/se-taylor-v1-fp64` | d 缓存 | 0.83 | 1,958
`tmp/runtime-models/NiBr2/trajectory-nibr2-gaussian-128-20261007-model` | c 模型副本 | 0.70 | 145

文件特别多的目录（包含不能删/不确定的项目；父子表是导航，不能相加）：

路径 | 路径占用 GiB | 文件路径数
---|---:|---:
`results/summaries/basis-size-comparison/training-trajectories` | 3.32 | 389,829
`tmp/v3-gated-evaluation/jax` | 2.21 | 260,525
`tmp/jax` | 0.05 | 108,217
`results/summaries/basis-size-comparison/cri3-g160-trajectory` | 1.34 | 81,350

不确定项按占用排序（以下是路径占用，尤其硬链接目录不能照此估算释放量）：

路径 | 类别 | 路径占用 GiB | 文件路径数 | 原因
---|---|---:|---:|---
`results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot` | b 输入图 | 34.26 | 20 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/energy-population-20261009-v1` | a 原始推理输出 | 28.31 | 1,440 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`experiments/v3-gated-evaluation-20261001` | a 原始推理输出 | 27.81 | 2,852 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/CrI3/directional-response-v1` | a 原始推理输出 | 19.13 | 1,962 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/energy-validation-x64in-20261009-v1` | a 原始推理输出 | 18.16 | 924 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/fp64-noise-validation-v1` | b 输入图 | 13.04 | 12 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/dft-label-audit-20261009-v1` | a 原始推理输出 | 11.01 | 560 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/directional-response-v1` | a 原始推理输出 | 9.68 | 981 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`experiments/batch-dependence-20261010` | a 原始推理输出 | 8.50 | 198 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/fp64-noise-validation-v1` | a 原始推理输出 | 8.18 | 422 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/CrI3/se-taylor-v1` | a 原始推理输出 | 7.99 | 819 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`experiments/a2-step-scaling` | b 输入图 | 7.69 | 20 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/CrI3/fp64-noise-validation-v1` | b 输入图 | 6.96 | 8 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/a1-noise-source-v1` | a 原始推理输出 | 6.51 | 630 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留
`results/NiBr2/se-taylor-v1` | a 原始推理输出 | 6.21 | 630 | 未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留

不能因为有报告就认定分析完整：analysis-directory-evidence.json 列出各实验的报告、计划文件、结果 CSV 行数及状态；没有把计划与逐任务结果对上的均标“不确定”。analysis-checks.json 对此前已核实的计划重新读结果、数行；current-plan-checks.json 还重新读取并比较了对应现行计划/manifest，确认定义未变；五个已清理实验还重新核对了既有结果 SHA256。


小文件方面，`results/summaries/basis-size-comparison` 的缓存约 **4.08 GiB / 471,459 个文件**、wide-pilot 缓存约 **2.62 GiB / 121,489 个文件**，以及 `tmp/v3-gated-evaluation/jax` 和 `tmp/jax`，均未完整对上生成依赖，先标“不确定”，不计入 124.35 GiB。完整列表见 candidates.csv。

当前及盘点期间观察到的作业依赖：

```text
23519|lws|PENDING|cri3-J-band-submit|/share/lws/projects/xdeeph|/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/step2-controller.sbatch
23516|lws|RUNNING|cri3-J-band-pilot|/share/lws/projects/xdeeph|/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/step2-pilot.sbatch
```

- CrI3 交换 J 链：`experiments/cri3-exchange-j-20261016-v1/` 全部；CrI3 四个正式 checkpoint、对应 split；`code/`、x64in 模板配置、nanotube 实验 control/ 和字体、bs4 reservation 脚本、`/data` 原始 CrI3 图、Intel/OpenMX/deeph-xlafix 环境。排队 controller 的后续计算也纳入保留。
- accuracy-paper 链：`experiments/accuracy-vs-paper-20261016-v1/` 全部；control/models.json 中八个模型、图和 split；原始配置、`code/`、x64in 模板和保护 SHA256 清单。dispatch/submit_formal.py 的后续任务也纳入保留。
- 正式模型来源也保留：特别是 `experiments/supercell-size-test-20261015-v1/control/models.json` 指向的 `tmp/runtime-models/NiBr2/` 模型。不能把 tmp 一锅端。所有已装环境，包括 deeph-xlafix、openmx-3.9-overlap，均不能删。
- dependencies.csv 保存具体文件/目录、作业编号、来源脚本和真实路径；配置中的总目录布局项另标说明，不当作读取整棵目录；job-*-source-snapshot.json 保存本轮读取的脚本/配置。清单还排除了其它候选重建所需的全部源图/模型。新作业随时可能出现，未来执行清理前要再查队列。

模型副本：本轮核对 **359 个目录**，其中 **199 个** 的 params/states 所含全部文件与保留原件 SHA256 一致；不意味着这些目录都可删，还要排除正式来源、作业、重建依赖及硬链接。model-copy-verification.json 给出原件位置，model-sha256.csv 给出逐文件校验；只涉及 params/states payload，配置/日志另行保留。

checkpoint：原件和训练状态 payload 按 inode 去重共 **86.88 GiB / 17,063 个文件**；按路径累加 **91.18 GiB / 17,940 个文件路径**（包括 runs/ 和 control/ 下训练保存的原件，路径口径；不含可疑副本）；单独 checkpoints/ 整目录 **9.28 GiB / 3,385 个文件**，runs/ 整目录 **22.54 GiB**。全部保留，不重训、不去重。

单独核对 wide-pilot/jobs：现存 **0.00 GiB（2,662,912 字节）/ 420 个文件**，原始 Hamiltonian 输出 **0.00 GiB**。上次约 227 GiB 不是当前可腾量；wide-pilot/inputs 仍有 **34.27 GiB** 输入图，生成来源未完整复核，保留。

可重新生成性与耗时：

实验 | 脚本 | 原始推理耗时 | 输入图准备
---|---|---|---
`results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | `control/reference-bootstrap-multicurve-20261009-v1/run_job.py` | 原回执CPU每任务4线程，推理任务时间合计5.65小时；不含能谱分析；并行墙钟依资源而定 | CPU生成；原记录无独立生成计时，无法可靠估算
`results/NiBr2/robust-implied-exchange-20261010-v1` | `control/robust-implied-exchange-20261010-v1/run_data.py` | 原回执CPU每任务4线程，推理任务时间合计2.51小时；不含能谱分析；并行墙钟依资源而定 | CPU生成；原记录无独立生成计时，无法可靠估算
`results/CrI3/se-taylor-v1-fp64` | `code/evaluation/a3_fp64.py` | 原任务运行时间合计4.07小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算
`results/NiBr2/se-taylor-v1-fp64` | `code/evaluation/a3_fp64.py` | 原任务运行时间合计3.37小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算
`results/CrI3/se-taylor-v1-fp64-x64in` | `code/tools/fp64_x64in_followup.py` | 原任务运行时间合计2.37小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间 | CPU准备；未单独计时，无法可靠估算
`experiments/fp64-mechanism-20261009` | `experiments/fp64-mechanism-20261009/inference.py` | 5个原GPU任务运行时间合计0.38小时（约23分钟）；不含准备/编译；CPU重跑无同协议计时，未知 | CPU准备，未单独计时；源图均在
`experiments/bs1-test-remeasure-20261010` | `experiments/bs1-test-remeasure-20261010/infer.py` | 8个成功组GPU infer日志合计1.62小时；CPU未知 | CPU merge_graph；无独立计时
`experiments/bs1-test-remeasure-20261010/run-20261011` | `experiments/bs1-test-remeasure-20261010/run-20261011/infer.py` | 8个成功组GPU infer日志合计1.60小时；CPU未知 | CPU merge_graph；无独立计时
`results/summaries/checkpoint-learning-20261010-v1` | `control/checkpoint-learning-20261010-v1/task.py` | 66 point回执需按精确入口和epoch复核；本轮不认定原始输出可删 | 不确定

regeneration-checks.json 本轮重新核对脚本、checkpoint、源图、split 等已知生成依赖。上表是历史回执的任务耗时合计，不是并行墙钟；CPU 每任务 4 线程时，核小时约为任务小时乘 4。没有独立计时就写未知；未运行任何复现、训练或推理。模型副本只需从已确认的原件复制，复制时间无记录；JAX 缓存需首次重编译，不能从缓存字节数可靠推算耗时。

回收站与打开的已删文件：

- `/share/.trash` 当前为 0 个文件（JuiceFS summary 显示 4 KiB 目录元数据）；`/share/lws/.trash` 不存在。只查看，未清空。
- 登录节点 `lsof -nP +L1` 没有列出条目。它提示 tracefs 无法 stat，且当前用户无法代表所有用户和计算节点；因此只能报告本节点可见范围，没有跨节点查进程。

清单使用方式与核对：

- candidates.csv 每行是“目录 × 类别”，**不是整目录删除命令**。大小字节/文件数已按 inode 全局去重，一份硬链接只归属第一次扫描到的行；路径占用字节/文件路径数另列，便于对照目录。候选建议量进一步扣除了全部硬链接，宁可少报。父子分组互斥、每个文件路径只进一个候选行；目录总览和大目录分类表是导航视图，不能相加。
- candidate-files.tsv.gz 是实际候选文件列表，已经排除完整审计结构、所有硬链接及保护依赖。validation.json 核对文件清单与候选可腾字节/文件数完全一致。
- overview-by-size.csv / overview-by-files.csv：/share/lws 一级、xdeeph 一级和二级目录，分别按大小/文件数排序。large-directories.csv / large-directory-categories.csv 覆盖所有超过 1 GiB 或 2 万文件的目录及类型。files.tsv.gz 是本轮全量普通文件快照，symlinks.json 单列符号链接。
- checkpoint 原件、训练状态、训练配置、训练日志、split、分析 CSV/JSON/汇总/图、/data 原始数据、methods/ 和 experiments/ 文档一律保留。h 类其它文件包含配置、脚本、日志、源码/安装文件，逐行扩展名及示例在 candidates.csv。
- 扫描错误 0 项；证据解析错误 1 项（空的旧 pilot-attempt JSON，不用于可删判据）。本轮所有检查在登录节点以 nice 19 / ionice idle、CPU 运行；本目录以外没有主动写入，删除、移动、提交作业和更新 HANDOFF 都是 0，没有更改/暂停/取消任何作业。

当前 `/share` 剩余 **3.253 TiB（3331.36 GiB）**，使用率 79%。共享盘的其它任务会继续改变这个数字。
