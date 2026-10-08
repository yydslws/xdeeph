# S3a：正交大圆与增量试点准备

依据附件 `SPECTRAL_SMOOTHNESS_PLAN.md`，以本次用户调整为准：加入 NiBr2 G160-long；只准备 S3a、按条件执行 S3b，不开展 S3c。S2 独立运行，本任务没有修改、取消或抢占任何 S2 任务，也不等待或修改 S1。

## 输入和试点清单

| 材料 / 模型 | 新增路径 | S2 直接复用 | 新曲线 | 独立 a/b jobs | 新状态（含闭合） |
| --- | --- | --- | ---: | ---: | ---: |
| CrI3 G160-long | 20_7 第二圈；32_6 两圈 | 20_7 第一圈 a/b | 3 | 6 | 438 |
| CrI3 B12-long | 20_7、32_6 两圈 | 无 | 4 | 8 | 584 |
| NiBr2 G96-long | 256 第二圈；181 两圈 | 256 第一圈 a/b | 3 | 6 | 438 |
| NiBr2 G160-long | 256 第二圈；181 两圈 | 256 第一圈 a/b | 3 | 6 | 438 |
| NiBr2 G128-long | 256、181 两圈 | 无 | 4 | 8 | 584 |
| 合计 | 17 条新增曲线 | 3 条 S2 曲线 | 17 | 34 | 2,482 |

G128-long 的正式运行标识为 `retrain-20261002-basis-gaussian-default128-long`。所有模型均绑定 long / budget 202000 checkpoint，epoch/hash 记录在各曲线 manifest，提交前重新核验；未训练或改写任何 checkpoint。

共享输入位于 `results/<material>/spec-rough-v1-s3/inputs/<structure>/circle{1,2}/`，共 8 份，每份 73 状态。各模型曲线 manifest、a/b 配置及提交脚本位于 `results/<material>/spec-rough-v1-s3/<model>/<structure>/circle{1,2}/`。S2 已覆盖的曲线没有新建推理任务。

## 第二条大圆与逐字节端点

实现：`code/evaluation/spectral/inputs.py`，公共接口 `great_circle_moments(magmom, target_index, *, circle)` 与 `write_great_circle(source_path, destination, source_index, target_index, *, circle)`。

令初始向量为 m₀，r=m₀/|m₀|。沿用历史 full_rotation 的切向量约定：依次尝试 x/y/z 轴，取第一个投影到 r 的切平面后模长大于 1e-8 的方向，归一化得到 t₁；t₂=r×t₁。两圈分别为 mⱼ(θ)=|m₀|(cosθ r+sinθ tⱼ)，旋转轴为 r×tⱼ，两轴互相正交，并共同经过初始方向。实际源图的 r、t₁ 和目标原子已与旧 benchmark manifest 比较。

每圈 0–355° 共 72 点，另有 360° 诊断点。除目标原子的角度外，所有磁矩行及 active/|m| 字节保持原样。0° 直接复制原始图所有字段的 NPY payload，包含原始 structure_id；360° 直接复制 0° 全部物理字段，不重新计算角度，仅更换 structure_id，以独立保存闭合预测。未知额外图字段同样保留。

每个 a/b job 使用同一个输入 NPZ；replicate 身份由 job 目录区分。0° 标识沿用源图的 `__zero-a` 后缀，不表示 b job 复用了 a 的预测。a/b 是独立进程，使用相同 fp32、seed42、target_symmetrize 和模型设置；共享 S3 模型专属编译缓存，不复用预测。该缓存与 S2 缓存分离。

实际验收记录：`control/spec-rough-v1-s3/input_validation.json`。8 份输入均通过源 0° 全字段字节比较、360° 全物理字段字节比较、非目标行与模长字段字节比较。轴内积绝对值最大 3.47e-18，Cartesian 模长数值漂移最大 8.88e-16。S3a 没有启动 GPU 推理。

## 条件提交与 S3b 产物

`code/evaluation/spectral_s3.py` 提供 `prepare / arm / submit / analyze` 四个命令。

`arm` 只登记不申请 GPU 的 CPU 门控 job，依赖 S2 首个试点分析/续交 job 16379 成功结束。随后 `submit` 只读检查：NiBr2 G96-long/256 的完整 220 个预测、三重复及伪闭合、四分区谱/图与成功的分析 job；S2 剩余两个模型的完整提交回执也必须存在。这样避免 S2 已写 analysis.json、尚未提交后续任务时的竞态。

S3b 的所有 GPU jobs 都使用 `afterok` 依赖三个 S2 分析 jobs，因此只有 S2 剩余任务结束之后才运行；新增 a/b jobs 再串行依赖，避免并发占用和部分重复的启动顺序歧义。不会更改任何 S2 job 的优先级、资源、依赖或状态。采用 `scontrol` 查看成功状态，老记录才回退 `sacct`，不依赖当前不可访问的 Slurm accounting 数据库。

若门槛不满足，阻止新增 GPU 提交并记录原因，不越过门槛。最终 CPU 收集 job 使用 `afterany`，即使推理失败也能显式记录未完成；完整输出及矩阵元对齐校验全部通过后才写完成标志。

S3b 完成后，各新曲线保存全部 146 个原始 HDF5、SHA-256 溯源、四分区 P/N 谱、闭合差和 0° 重复差、PNG/SVG log 功率图。复用的 S2 曲线只读取其 a/b 谱和诊断，确认材料/模型/结构/路径/checkpoint 对齐，再在 S3 目录绘图。共有 20 条曲线、80 张分区 P/N 图，材料级数据写入 `results/<material>/spec-rough-v1-s3/pilot_spectra.csv` 和 `pilot_closure.csv`；完成或失败报告写入 `experiments/spectral-smoothness/s3b.md`，状态保存在 `control/spec-rough-v1-s3/`。

## 未运行的候选参数流程

独立脚本：`code/evaluation/spectral_candidates.py`。S3a/S3b 不调用其计算或绘图流程，只复用覆盖校验函数。

该脚本要求全部 20 曲线 × 4 分区 × 37 阶（含 DC）完整、无重复、有限且非负的 P/N。按材料和分区，对相同阶数分别取试点曲线 P、N 的中位数，输出首次 median(P)<10×median(N) 的整数阶数及“未冻结”候选；这是对计划中中位数规则的明确实现。near-target 是主分区，其余三个分区仅供检查，不自动改主分区。DC 排除；检查 1–36 阶，若交点只有 Nyquist 36 阶，保留交点诊断但不输出可用 K，因为没有高阶尾部。无交点和零噪声显式给出原因，不加入 epsilon。每个材料分别给候选，不跨材料合并。

脚本在一个必须不存在的新 review 目录保存全部 P/N 图和中位谱图及候选 JSON/CSV；不选择平台区间、不冻结 K、不计算 E/ρ、不写 CURRENT.md。如下命令仅记录供以后另行执行，本任务没有运行：

```bash
PYTHONPATH=code /share/lws/environments/deeph/bin/python code/evaluation/spectral_candidates.py \
  --output results/summaries/spec-rough-v1-s3-unfrozen-review
```

候选不能代替后续人工审阅和正式冻结；本任务边界明确止于 S3b。重复差只估计重复间变化，不能识别共享的确定性误差。两结构试点不作正式八曲线模型聚合或排名；结构 bootstrap 也不能覆盖全部推理噪声不确定性。

## CPU 测试与命令

新增 `code/tests/current/test_spectral_s3.py`：合成方向及极点下的模长、正交轴、历史第一圈一致性；源字段与未知字段的无损拷贝；原始 0° 和闭合物理字段逐字节相同；输入校验；候选交点/零噪声/Nyquist/缺失覆盖；门槛和独立依赖/idempotence；合成完整 a/b HDF5 的新谱分析及原始预测保持不变。

```bash
PYTHONPATH=code JAX_PLATFORMS=cpu /share/lws/environments/deeph/bin/python \
  -m unittest discover -s code/tests/current -p 'test_spectral*.py' -v
PYTHONPATH=code JAX_PLATFORMS=cpu /share/lws/environments/deeph/bin/python \
  -m unittest discover -s code/tests/current -p test_directional_metric_benchmark.py -v
PYTHONPATH=code JAX_PLATFORMS=cpu /share/lws/environments/deeph/bin/python \
  code/evaluation/spectral_s3.py prepare
PYTHONPATH=code JAX_PLATFORMS=cpu /share/lws/environments/deeph/bin/python \
  code/evaluation/spectral_s3.py arm
```

测试日志位于 `tmp/spectral-s3-tests.log`，准备及复核日志位于 `tmp/spectral-s3-preparation{,-recheck}.log`。保留旧 benchmark、se-taylor-v1、HANDOFF 与所有持久科研数据；没有创建 `methods/spectral_smoothness/CURRENT.md`。

## S3a 验收与条件任务登记

| 项目 | 验收结果 |
| --- | --- |
| 第二条大圆与实际源图验证 | 8 份共享图、每份 73 点，全部通过 |
| 0° 原始全字段 / 360° 物理字段 | 逐字节一致 |
| 增量准备 / S2 复用 | 17 条新增曲线（34 jobs，2,482 状态）/ 3 条复用 |
| CPU 测试 | 谱相关 39/39；directional benchmark 9/9 |
| 候选 K 流程 | 已实现，未在试点数据运行 |
| 条件门控 | CPU job 16381，afterok:16379，无 GPU 资源 |
| 当前 S3b GPU 推理 | 尚未提交；须通过 S2 试点，并依赖 S2 剩余分析 jobs |
| S3c / K / CURRENT.md | 未执行 / 未冻结 / 未创建 |

S3a 已完成，S3b 由条件门控等待 S2 通过并排在剩余任务之后，完整结束时另写 s3b.md 验收表并停止。
