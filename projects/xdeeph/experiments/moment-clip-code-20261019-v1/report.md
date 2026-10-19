磁性原子磁矩大小截断已写成共用代码 `code/common/moment_clip.py`，本次新增入口 `prepare_moments` 在 `control/integration.py` 中于序列化推理图前调用，旧推理入口默认行为未改。
全部回归测试及两个现有测试目录均通过：新增单元 7 项通过，慢测试 1 项通过；current 为 172 项、OK (skipped=1)，smoothness 为 54 项、OK（完整输出见对应日志）。

- `magmom` 列定义核验：现有图为 `[flag, magnitude_muB, theta_deg, phi_deg]`，与 `code/evaluation/smoothness/inputs.py:to_cartesian`、原有 fm-reference 脚本相符。接口仅赋值 NiBr2 的 Ni / CrI3 的 Cr 的第 1 列；配体、方向和 flag 的字节保留，返回独立同 dtype 副本。`enabled=False` 返回原值副本与空记录；`check_moments_in_range` 仅报告。
- 训练范围来源 CSV SHA256：`5a170655bae723a0b48946c1fb468a02b46e0bff14b29a2b2490447cace48497`。Ni 范围 `[1.3788100481033325, 1.3879599571228027]` μB，Cr 范围 `[3.303100109100342, 3.597399950027466]` μB。
- `model-split-verification.json` 核对了 10 个相关模型：实际 split 与 CSV 指定 split 的 SHA256 均相同，且与原审计开始时的 split SHA256 相同。本次推理使用 NiBr2-G96-long seed42。基础接口可接收逐模型核验后的 `training_range`，新增入口要求显式传入 split；不同 split 从该模型训练 ID 对应图的 x/magmom 重算，不套用 CSV 范围。该分支以仅含 264 的不同 split 测试通过；自定义训练图须传 `graph=`。
- 全部 1480 个构型（NiBr2 500、CrI3 980）的截断原子集合与 `outside-atoms.csv` 中 Ni/Cr 行完全相同：NiBr2 129/2、264/5（原子序号从 0 开始），CrI3 无。129/264 恰好截到下限，4/171 的 Br 不变；范围内字节不变、方向/flag、禁用、幂等、上下限、输入校验、空记录和原样推理原因均覆盖。
- 慢测试 CPU Slurm 作业 30116：fp64、bs=1，不请求 GPU，实际运行设备由 receipt 核验。264 原能量 `-8098.65934437234` eV，截断后 `-8168.497690864298` eV，变化 `-69.83834649195887` eV；历史期望 `-69.83834649195887` eV，相对误差 `0.0`。原审计引用的 264 扫描实际保存于 `experiments/frozen-vs-full-response-20261018-v1/supplementary/magnitude264-scan/NiBr2-G96-long/statistics.json`，比较训练下限中心点 grid_index=10，未改其内容。
- 107 截断开/关的 H 最大绝对差 `0.0`；实际序列化输入回读确认 fp64 且仅目标大小改变。`integration/statistics.json` 保存数值证据，`integration/run/receipt.json` 保存配置、运行设备、源 hash、中间 H hash 和清理凭证。
- 新入口在每个模型/构型/状态目录写 `clipped-moments.json`，无改变为 `[]`，并写 `moment-clip-provenance.json`。本目录根部另保存聚合逐原子记录；本次实际只有 264__clip 的原子 5 一条。诊断原样推理写明回归对照原因，保存越界报告但不修改。使用方法见 `usage.md`。
- 测试摘要：unit `OK (skipped=1)`（8 项含默认跳过的慢测，6.619 s）；current `OK (skipped=1)`（172 项，339.938 s）；smoothness `OK`（54 项，30.784 s）；手动 slow `OK`（1 项，150.304 s）。current 的 1 项跳过即本次慢测，已单独实际执行通过；日志中的既有 ResourceWarning 不影响测试通过。
- 首次 current 全套 172 项有 1 项失败（`current-tests-first.log`）：作业状态测试固定 2026-10-01 的提交时间已超出生产近期记录窗口。仅把该测试 setUp 中的两条提交时间改为当前 UTC 时刻，保留生产作业状态实现不变；定向 8 项通过（`job-status-tests.log`），再重跑 current 全套得到上面的通过结果。
- 开始/结束 SHA256 见 `sha256-start.json` / `sha256-end.json`：核验 409 个受保护文件，差异为项目 AGENTS.md 授权新增的一行（`AGENTS.diff`）和已有作业状态测试的日期夹具修正（`job-status-test.diff`）。HANDOFF、旧模型、split、输入图、旧共用代码和所用旧审计/扫描结果的受保护文件均未变；不修改受保护包，不训练、不运行 DFT。
- 资源：模型 epoch 只通过节点本地运行目录中的只读链接读取，无 checkpoint 复制后删除。中间图、H、新编译缓存均在节点 `/tmp`；任务独有 scratch 已在源 hash/结果校验后清理，峰值 145,266,295 bytes，峰值 RSS 4,927,733,760 bytes。记录目录执行时大小 162,955 bytes；交付时的大小和 /share 剩余空间见 completion.json，低于 2 GiB 新增限制。开始/结束 /share 剩余空间同时记录于 hash 文件（共享盘可能受其它作业影响）。
