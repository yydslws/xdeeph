# papp 服务器与项目规则

本文件适用于从本项目提交到 papp 的任务。

## 项目级数据保护

执行代码、训练、评估或清理任务前，必须同时读取并遵守：

- `/share/lws/AGENTS.md`
- `/share/lws/projects/xdeeph/AGENTS.md`

checkpoint、参数、训练状态以及配置和训练证据属于持久数据。新训练（包括评估用短训）
统一写入项目 `runs`；`results`、`experiments`、`tmp` 中已有的权重也受保护。
清理中间产物不包含删除这些数据的授权，不得按 `outputs`、`source-compatible`、`runs`
等目录名递归删除，也不得仅按 `.h5`、`.npz` 等扩展名批量删除。具体保护范围、
checkpoint 身份校验和清理检查要求见项目根目录 `AGENTS.md`。

## 项目路径速查

检查 papp 或管理任务时使用下面的 SSH 别名：

```bash
ssh papp-gpu-bz
```

项目的运行真源在 papp，本地目录只作为审阅镜像。使用以下固定路径，不要再搜索其他副本：

| 用途 | papp 路径 |
|---|---|
| 代码 | `/share/lws/projects/xdeeph/code` |
| 运行目录和 checkpoint | `/share/lws/projects/xdeeph/runs` |
| 结果 | `/share/lws/projects/xdeeph/results` |
| 实验和 manifest | `/share/lws/projects/xdeeph/experiments` |
| 临时文件 | `/share/lws/projects/xdeeph/tmp` |
| Slurm 日志 | `/share/lws/slurm` |

本地审阅镜像是 `/Users/yydslws/Desktop/H➕F调参`。生成的本地审阅文件通常位于
`outputs/lifecycle/`。

### 运行环境

记录中的历史路径 `/home/lws/software/env/DeepH-pack-v3` 可能不存在。当前已验证的 v3
运行环境是：

```text
/share/lws/environments/deeph/bin/deeph
/share/lws/environments/deeph/bin/python
```

该环境报告 DeepH-pack/deepx `1.3.2`、Python `3.12.12`。v3 checkpoint 不得使用
`/home/lws/software/env/DeepH-pack-v2`。检查运行环境时使用：

```bash
ssh papp-gpu-bz '/share/lws/environments/deeph/bin/deeph --version'
```

### 当前 capacity benchmark 来源

当前 capacity-scan 候选只由以下文件定义：

```text
/share/lws/projects/xdeeph/experiments/capacity-scan-20260929/manifest.json
```

对应的运行目录位于：

```text
/share/lws/projects/xdeeph/runs/<material>/runs-v3/capacity-scan-*/
```

允许的网格是 Gaussian `n96`、`default128`、`n160`，以及 Bessel `n12`、`n16`、`n20`。
Gaussian 的 `basis_num = 0` 是配置 sentinel，展示和比较时等价于有效值 128。历史
`c2/c3/c4/c6` 以及旧的 `n192/n288/n384/n576` 运行只作为只读历史保留，不进入当前排名。

### 任务状态和日志

在本地目录执行以下命令查看 papp：

```bash
ssh papp-gpu-bz 'squeue -u lws -o "%.10i %.45j %.2t %.10M %.10l %.4D %R"'
ssh papp-gpu-bz 'sacct -u lws --starttime today --format=JobID,JobName,State,Elapsed,ExitCode'
ssh papp-gpu-bz 'ls -lt /share/lws/slurm | head -40'
```

已知 job id 后，用以下命令查看实际脚本和路径：

```bash
ssh papp-gpu-bz 'scontrol show job -o <JOBID>'
ssh papp-gpu-bz 'tail -n 80 /share/lws/slurm/<job-name>-<JOBID>.out'
ssh papp-gpu-bz 'tail -n 80 /share/lws/slurm/<job-name>-<JOBID>.err'
```

查看某个 run 的完成证据和最近文件：

```bash
ssh papp-gpu-bz 'find /share/lws/projects/xdeeph/runs/<material>/runs-v3/<run-id> -maxdepth 4 -type f -printf "%TY-%Tm-%Td %TH:%TM %s %p\\n" | sort -r | head -40'
```

## Slurm 提交

- 项目任务提交到 `gpu` 分区。
- 项目任务固定到 `qdd10nb24a10g1`。
- 提交脚本必须明确包含：

  ```bash
  #SBATCH --partition=gpu
  #SBATCH --nodelist=qdd10nb24a10g1
  ```

- 必须明确申请 GPU，通常使用 `#SBATCH --gres=gpu:1`，除非任务另有记录的资源要求。
- 提交前检查生成的脚本，并在可行时运行 `sbatch --test-only`，确认分区、节点、GPU
  请求和输出路径。

## 存储和路径

- 在 papp 上只在 `/share/lws` 工作，包括工作目录、代码编辑、测试、临时文件和缓存。
  不得在根分区、`/home/lws` 或 `/tmp` 创建项目工作文件。本地目录仅是审阅镜像。
- 执行命令和生成任务脚本时，设置 `TMPDIR`、`TMP`、`TEMP` 为
  `/share/lws/projects/xdeeph/tmp`，设置 `XDG_CACHE_HOME`、`MPLCONFIGDIR`、
  `JAX_COMPILATION_CACHE_DIR`、`PYTHONPYCACHEPREFIX` 为该目录下的独立子目录。
  先在 `/share` 创建这些目录，不修改 `HOME`。
- 存储 preflight 检查项目实际工作、输出、临时文件和 Slurm 日志所在文件系统。
  根分区使用率或空闲空间不得单独阻止 `/share` 上的任务提交。调度器若实际报错，
  记录真实错误并处理，不用根分区空间推测提交失败。
- Slurm 日志、运行输出、checkpoint 和生成文件不得写入 `/home/lws`，统一使用 `/share`。
- 使用以下规范项目路径：

  - Code: `/share/lws/projects/xdeeph/code`
  - Runs: `/share/lws/projects/xdeeph/runs`
  - Results: `/share/lws/projects/xdeeph/results`
  - Temporary files: `/share/lws/projects/xdeeph/tmp`
  - Slurm logs: `/share/lws/slurm`

- 默认 Slurm 日志路径为：

  ```text
  /share/lws/slurm/%x-%j.out
  /share/lws/slurm/%x-%j.err
  ```

- `~/workdir/xDeepH` 是指向 `/share/lws/projects/xdeeph/code` 的软链接；创建或引用文件时，
  优先使用规范的 `/share/lws` 路径。

## basis 命名

- Gaussian basis 直接使用 `basis_num` 表示，例如 `basis_num = 96`、`128` 或 `160`。
- Bessel basis 直接使用 `basis_num` 表示，例如 `basis_num = 12`、`16` 或 `20`。
- 需要目录名或 run id 时，使用 `basis-gaussian-n96`、`basis-bessel-n16` 这类名称。
- 不得新增或使用 `c2`、`c3`、`c4`、`c6` 等倍数别名。
- 默认 Gaussian 配置保持写成 `basis_num = 0`。它是 sentinel，在标签、比较和重复检测中
  等价于有效 basis 128。显式 Gaussian `basis_num = 128` 与 sentinel 等价，不得重复提交。

## 重复提交检查

- 执行 `sbatch` 前，按材料、basis 类型、有效 basis 数（Gaussian 0 等价于 128）、backbone、
  seed、调度预算以及相关网络/优化器设置查找已有 run。
- 优先复用已有目录、活动任务、已完成结果或有效 checkpoint，避免重复提交。
- 只有已有 run 明确标记为 failed/cancelled，或明确请求了新的 run id/配置时才重新提交；
  复用时记录对应 job 或结果，不创建重复任务。

## 提交前检查

提交项目任务前：

1. 确认 `--partition=gpu`、`--nodelist=qdd10nb24a10g1` 和 GPU 请求。
2. 确认 `--output`、`--error`、checkpoint、run 和 result 路径不使用 `/home/lws`，并且都解析到 `/share/lws`。
3. 运行 `sbatch --test-only`，修复所有提交错误后再使用 `sbatch`。

这些是本项目的工作规则，并不表示 Slurm 全局只允许在该节点运行任务。`gpu` 分区还包含其他节点，
但本项目任务有意固定到 `qdd10nb24a10g1`。
