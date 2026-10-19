# xDeepH 工作规则

适用于 `/share/lws/projects/xdeeph`。

这是科研项目。当前科研任务优先于代码仓库治理。

## 工作方式

- 开始任务时先读 `HANDOFF.md`，然后直接处理当前任务。
- 优先复用现有代码和结果，用最小修改完成任务。
- 新实验推理前用 code/common/moment_clip.py 把 Ni/Cr 磁矩大小截断到训练范围，并保存 clipped-moments.json；需要原样推理时写明原因。
- 只检查与当前任务直接相关的状态，不做通用环境巡检。
- 只做必要的针对性验证。
- 不阻塞当前任务的旁支问题先不处理。
- 需要明显扩大任务范围时，先询问用户。
- 用户要求实际执行时，检查通过后直接执行。

对于任务提交：

`dry-run`、preflight、`sbatch --test-only` 都只是检查，不算完成。

默认流程：

1. 查看相关状态
2. 最小修改
3. 针对性验证
4. 实际执行
5. 简洁汇报

## 文档职责

- `HANDOFF.md`：当前主实验、当前进度和下一步
- `experiments/`：具体实验定义和科学结论
- `methods/`：正式评价方法
- `results/`：单模型结果和汇总结果
- `control/`：任务状态、提交记录和模型路径
- `runs/`：训练运行目录
- `checkpoints/`：保存模型
- `datasets/`：数据和 split 说明
- `tmp/`：临时文件

不要把当前实验状态长期写进本文件。

## 数据保护

checkpoint、params、states、训练配置、dataset split、训练日志和科研原始数据都必须保留。

2026-10-10 用户明确授权本次 A 类紧急清理：未被活动作业使用的 JAX 编译缓存、`/share/lws/cache/uv`、本项目 `tmp/` 内确认可删除且不被活动作业依赖的临时文件；已逐个核实分析结果完整且非空的实验原始推理 Hamiltonian 输出（每实验每模型保留一个结构的完整原始输出）。此授权仅适用于本次清理。

运行或排队作业目录及依赖将读取的输出保留，不暂停、取消或修改作业；无法确认分析完整的目录跳过并报告。任何 checkpoint（params/states）、dataset split、训练配置、训练日志、输入图、结果 CSV/汇总、`/data` 原始数据集、`methods/` 和 `experiments/` 文档绝对不删。上述保护同样适用于 `tmp/`。

删除前清单保存至 `control/cleanup/a-class-deletion-20261010.csv`，记录路径、大小、实验及分析结果文件；先缓存后逐实验清理并记录释放空间，结束检查 `/share` 剩余空间。

本次执行须按模型保留审计结构的全部原始扰动输出；共享缓存、tmp 下运行环境及任何活动作业依赖不能因属于缓存或临时目录而删除。删除清单和逐实验执行日志永久保留。

正式模型：

`checkpoints/<material>/<run_id>/model`

训练输出：

`runs/<material>/<run_id>/outputs/`

检查模型优先使用现有记录和明确路径，不从项目根目录无目的递归扫描。

## 运行环境

项目：

`/share/lws/projects/xdeeph`

Python：

`/share/lws/environments/deeph/bin/python`

DeepH：

`/share/lws/environments/deeph/bin/deeph`

使用项目现有 Slurm 配置，不自动切换到旧 `/home/lws` 环境。

## HANDOFF

只有用户明确要求“更新 HANDOFF”“更新交接”或同义请求时才修改 `HANDOFF.md`。

这份已经足够约束 Codex 了，不需要再列二三十条“不要”。
