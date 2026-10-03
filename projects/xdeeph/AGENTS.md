# xDeepH 工作规则

适用于 `/share/lws/projects/xdeeph`。

这是科研项目。默认目标是推进当前科学任务，不是治理整个代码仓库。

## 执行原则

如果有两种方案：

A. 用局部小改动完成当前任务  
B. 做更统一、更优雅的全局重构

默认选择 A。

遵守：

- 严格限制在用户明确要求的范围内。
- 只做完成当前任务所需的最小修改。
- 不主动重构无关代码。
- 不主动统一 schema、gate、benchmark、registry、workflow 或历史结构。
- 不阻塞当前任务的问题不要顺手修。
- 已有代码能复用就直接复用。
- 默认只跑针对当前修改的测试，不跑全量测试。
- 如果认为必须扩大范围，先询问用户。

默认流程：

1. 检查当前状态
2. 做最小修改
3. 做针对性验证
4. 执行实际任务
5. 简洁汇报

`dry-run`、preflight、`sbatch --test-only` 都只是检查，不算任务完成。

如果用户要求“提交任务”，检查通过后必须实际提交，并汇报 job ID。

---

## 操作任务模式

当用户要求的是以下任务：

- 查看任务状态
- 提交训练
- 提交测评
- 取消任务
- 补齐缺失任务
- 检查某批模型是否完成

将其视为“操作任务”，不是代码重构任务。

操作任务默认遵循：

1. 先一次性列出目标对象及当前状态。
2. 根据现有事实决定哪些需要提交、跳过或等待。
3. 做最少的必要检查。
4. 立即执行实际操作。
5. 最后汇报 job ID 和剩余 blocker。

除非现有代码确实无法完成提交，否则不要修改代码。

如果必须修改代码：
- 只修改直接阻塞当前任务的局部代码；
- 修改后只做针对性验证；
- 验证通过立即继续原任务；
- 不顺手修其他系统。

不要为了操作任务去统一：
- registry
- gate
- benchmark
- lifecycle
- schema
- provenance
- historical records

除非它们直接阻塞当前操作。

在提交任何有依赖关系的任务前，先检查依赖是否满足。
不要先提交再发现依赖不满足然后取消。

操作任务的目标是完成操作，不是把仓库整理得更完整。

---

## 当前科研主线

当前主实验：

**Basis Size Comparison**

研究 radial basis 的：

- `basis_type`
- `basis_num`

对以下量的影响：

- Hamiltonian validation MAE
- fixed-|m| magnetic directional smoothness

当前网格：

Gaussian：

- 96
- 128
- 160

Bessel：

- 12
- 16
- 20

Gaussian 配置中的 `basis_num = 0` 表示默认 **Gaussian 128**。

当前实验不要使用 c2/c3/c4/c6 等相对命名。

Gaussian 与 Bessel 的 basis 数量尺度不同，不要求使用相同绝对大小。

除非用户明确要求，不把 Gaussian 32/64、Bessel 32/64 等历史或 supporting runs 加入当前主实验。

---

## short / long

当前实验希望同一 basis 配置有对应 short / long。

配对时保持：

- material
- dataset / split
- backbone
- optimizer
- batch
- blocks
- seed
- basis_type
- basis_num

一致，只改变训练 budget。

已有 completed 或 RUNNING/PENDING 的对应任务不要重复提交。

不要用不同 backbone 或其他历史模型替代缺失模型。

---

## directional smoothness

正式方法见：

`methods/directional_smoothness/CURRENT.md`

当前正式指标是：

**Directional Taylor Residual (DTR)**

保持现有：

- fixed-|m|
- 4 个 validation structures
- 2 个 tangent directions
- signed perturbations
- cubic Taylor fit
- 完整 Hamiltonian

除非用户明确要求，不修改科学定义。

对于 Basis Size Comparison：

只要训练完成且 checkpoint 可用，就计算 DTR。

MAE gate：

`MAE <= 1.20 * best comparable validation MAE`

只用于后续 accuracy-smoothness 比较，不决定是否测 DTR。

Radial / magnitude response 只作为诊断，不是当前科学主线。

---

## smoothness 存储

smoothness evaluation 使用 streaming：

对每个 structure：

1. infer
2. 立即计算统计量
3. 保存小型结果
4. 删除本 structure 新生成的可重复 inference 中间文件
5. 处理下一个 structure

不要先保存所有 structure 的 Hamiltonian 再统一统计。

可以删除的仅限：

本次 evaluation 新产生、已经统计完成、可由现有 checkpoint 和输入重新生成的临时 prediction/cache。

不要借此删除历史结果、训练数据或模型。

---

## 文件职责

- `methods/`：科学方法
- `experiments/`：实验定义和科学结论
- `code/`：当前实现
- `runs/`：训练输出
- `checkpoints/`：正式保存模型
- `results/`：测评结果
- `control/`：任务状态、提交记录、模型映射
- `datasets/`：数据和 split 说明
- `tmp/`：临时文件

单模型结果：

`results/<material>/<evaluation-method>/<run_id>/`

汇总结果：

`results/summaries/`

科学结论：

`experiments/<experiment>/results.md`

不要把机器任务状态当成科学结论。

---

## HANDOFF

`HANDOFF.md` 只在用户明确要求“更新 HANDOFF”或“更新交接”时修改。

普通代码修改、训练提交或测评完成都不要自动更新。

---

## 模型保护

所有 checkpoint、params、states、`*.pytree`、train.toml、variables.json、dataset split 和训练记录都必须保护。

正式模型位置：

`checkpoints/<material>/<run_id>/model`

训练输出：

`runs/<material>/<run_id>/outputs/`

模型索引：

`control/mappings/models.json`

检查模型时优先使用：

1. model index
2. experiment/run 记录
3. 明确的 checkpoint 路径

不要因为路径字段缺失，就从整个项目根目录递归扫描模型。

缺失原始 checkpoint 就标记 unavailable。

未经授权：

- 不替换
- 不冒充
- 不重新训练
- 不改写历史身份

---

## 运行环境

项目：

`/share/lws/projects/xdeeph`

Python：

`/share/lws/environments/deeph/bin/python`

DeepH：

`/share/lws/environments/deeph/bin/deeph`

不要自动退回旧 `/home/lws` 环境。

GPU 任务通常使用：

- partition: `gpu`
- node: `qdd10nb24a10g1`
- GPU: 1

日志：

`/share/lws/slurm/%x-%j.out`
`/share/lws/slurm/%x-%j.err`

提交前：

1. 检查配置
2. DeepH dry-run
3. `sbatch --test-only`
4. 正式提交

---

## Slurm 状态

优先使用：

- `squeue`
- `sacct`
- `scontrol`
- Slurm stdout/stderr
- `control/` 中的提交记录

如果 accounting 不可用，任务不在 queue 只能标记为 `UNKNOWN`，不能直接判断为失败。

---

## 最重要的三条

1. **能局部解决，就不要全局治理。**
2. **不阻塞当前任务的问题，不要顺手修。**
3. **dry-run / test-only 是检查，不是任务完成。**
