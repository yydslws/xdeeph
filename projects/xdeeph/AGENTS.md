# xDeepH 工作规则

适用于 `/share/lws/projects/xdeeph`。数据保护底线遵守上级 `/share/lws/AGENTS.md`。这是科研项目，当前科研任务优先于代码仓库治理。

## 工作方式

- 开始任务先读 `HANDOFF.md`，然后直接处理当前任务；只检查相关状态与必要验证。
- 写新函数、新规则前，先搜项目里有没有现成的；优先复用现有代码和结果，最小修改完成任务。
- 提交被 `code/.git/hooks/pre-commit` 文件大小钩子拒了，照报错按功能拆文件再提交。
- 新实验推理前用 `code/common/moment_clip.py` 把 Ni/Cr 磁矩大小截断到训练范围，并保存 `clipped-moments.json`；需原样推理时写明原因。
- `dry-run`、preflight、`sbatch --test-only` 只是检查，不算完成。
- 仅在用户明确要求更新交接时才修改 `HANDOFF.md`。

## 文档与目录路标

- `HANDOFF.md`：当前主线与下一步（不把临时实验状态写进本文件）
- `experiments/INDEX.md`：全部实验目录与生命周期
- `methods/`：正式评价方法（光滑性主指标见 `methods/fourier_smoothness/CURRENT.md`）
- `results/`：单模型与汇总结果；`control/`：任务状态、映射与同步配置
- 正式模型：`checkpoints/<material>/<run_id>/model`；训练输出：`runs/<material>/<run_id>/outputs/`

## 运行环境

- 项目目录：`/share/lws/projects/xdeeph`
- Python：`/share/lws/environments/deeph/bin/python`
- DeepH：`/share/lws/environments/deeph/bin/deeph`
- 使用项目现有 Slurm 配置，不切回旧 `/home/lws` 环境。
