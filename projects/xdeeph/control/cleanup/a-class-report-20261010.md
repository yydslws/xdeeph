# 2026-10-10 A 类紧急清理执行报告

删除 49,556 个文件，按最后一个硬链接解除后的文件分配块统计释放 518.47 GiB。保留 150 个实验/模型组合的审计结构，合计 4,830 个完整原始输出文件。

/share 当前可用空间：592.17 GiB。共享盘上其他作业继续运行，因此 df 净变化与本次文件释放量可能不同。

两级 AGENTS.md 已记录本次有限授权。未暂停、取消或修改作业；未删除 checkpoint、split、训练配置/日志、输入图、结果 CSV/汇总、科研原始数据集或 methods/experiments 文档。

删除前完整清单：a-class-deletion-20261010.csv；逐文件及逐实验日志：a-class-execution-20261010.jsonl；审计清单：a-class-audit-samples-20261010.csv；分析结果 SHA256：a-class-analysis-proofs-20261010.json。

| 类别或目录 | 删除文件数 | 释放 GiB | 保留审计结构数 | 核验或跳过原因 |
|---|---:|---:|---:|---|
| 未被活动作业使用的旧 JAX 编译缓存 | 8,491 | 7.71 | 0 | 已完成；uv 对仍被环境硬链接引用的数据未计为释放 |
| uv 缓存 | 9,019 | 2.47 | 0 | 已完成；uv 对仍被环境硬链接引用的数据未计为释放 |
| 原始推理 Hamiltonian（汇总） | 32,046 | 508.29 | 150 | 已完成；uv 对仍被环境硬链接引用的数据未计为释放 |
| `results/CrI3/se-taylor-v1` | 441 | 4.30 | 7 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/CrI3/se-taylor-v1-fp64` | 756 | 14.69 | 12 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/CrI3/se-taylor-v1-fp64-x64in` | 756 | 14.69 | 12 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/CrI3/spec-rough-v1-s1-reanalysis` | 1,314 | 12.81 | 6 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/NiBr2/se-taylor-v1` | 126 | 1.24 | 2 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/NiBr2/se-taylor-v1-fp64` | 756 | 14.86 | 12 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/NiBr2/spec-rough-v1-s1-reanalysis` | 1,314 | 12.96 | 6 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/summaries/checkpoint-learning-20261010-v1` | 17,754 | 346.30 | 66 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/CrI3/directional-response-v1` | 5,886 | 57.39 | 18 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/NiBr2/directional-response-v1` | 2,943 | 29.03 | 9 | 分析非空及结构覆盖已核验，分析结果 SHA256 保持不变 |
| `results/CrI3/a1-noise-source-v1` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/CrI3/dtr-seed-variance-20261010-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/CrI3/fp64-noise-validation-v1` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/CrI3/se-taylor-v1/batch-4` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/blocks-5` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/irreps-medium-wide` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/irreps-wide` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/wide-batch-4` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/wide-batch-4-long` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/wide-blocks-5` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1/wide-blocks-5-long` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n96-cpu-pilot` | 0 | 0 | — | 分析结构/方向覆盖未通过预期完整性检查，保留原始输出 |
| `results/CrI3/spec-rough-v1-s2` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/CrI3/spec-rough-v1-s3` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/NiBr2/a1-noise-source-v1` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/NiBr2/dft-label-audit-20261009-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/energy-population-20261009-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/energy-validation-x64in-20261009-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/fp64-noise-validation-v1` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/NiBr2/heisenberg-reference-20261009-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/physical-scale-fp64-20261009` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/NiBr2/reference-bootstrap-multicurve-20261009-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/robust-implied-exchange-20261010-v1` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `results/NiBr2/s2-jitter-n3-fp64-v1` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/NiBr2/se-taylor-v1/basis-bessel-n32` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-bessel-n64` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-gaussian-n192` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-gaussian-n192-long` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-gaussian-n64` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-gaussian-n96` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/se-taylor-v1/basis-gaussian-n96-long` | 0 | 0 | — | 模型根目录缺少可确认完成的 metrics-detail.csv；不能可靠认定旧尝试已全部分析，保留原始输出 |
| `results/NiBr2/spec-rough-v1-s2` | 0 | 0 | — | 未建立逐模型的完整分析覆盖核验；保留全部原始输出 |
| `results/summaries/basis-size-comparison` | 0 | 0 | — | 保留活动/排队作业所用实验及历史依赖（保守按整个实验保留） |
| `tmp` | 0 | 0 | — | 活动训练使用 TMPDIR、pycache、cache、matplotlib 和 smoke runtime；除核实的 JAX 编译 blob 外不清理 |
| `experiments` | 0 | 0 | — | 实验目录原始输出未建立完整性/审计分组核验，文档全部保留 |
| `/share` 当前可用 | — | 592.17 | — | 清理结束后实测 |

空间统计使用 GiB（2^30 字节）。仅逐文件 unlink 清单内的文件，没有递归删除目录。未核实的 tmp 临时文件和 experiments 原始输出保持不变。
