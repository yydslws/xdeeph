# xDeepH 工作规则

适用于 `/share/lws/projects/xdeeph`。

这是科研项目。当前科研任务优先于代码仓库治理。

## 工作方式

- 开始任务时先读 `HANDOFF.md`，然后直接处理当前任务。
- 优先复用现有代码和结果，用最小修改完成任务。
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

## 推理、评测与训练 batch 规则

- 推理和评测一律使用 `deeph infer`，且 `batch_size=1`。
- 只使用 `batch_size=1` 训练的模型；以模型保存的 `train.toml` 为准。
- “续算 + `max_epoch=0`”的 test 会沿用源模型的 batch 设置，不能用于检验 `bs=1` 下的精度。
