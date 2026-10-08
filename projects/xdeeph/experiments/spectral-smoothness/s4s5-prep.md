# S4/S5 CPU 流水线准备

2026-10-08（Asia/Shanghai）。仅准备代码、配置和验证，未提交Slurm或推理；S1/S2/S3b的作业、配置、输入、缓存和已有结果未修改。未冻结K、平台区间或创建CURRENT.md。

## S4 接口与24模型覆盖

入口：`code/evaluation/spectral_s4.py` 的 `prepare / submit / submit-all / analyze`。准备清单位于 `experiments/spectral-smoothness/s4-prepared/preparation.json`。

覆盖2材料×6basis×short/long共24模型；每模型四正式结构×两大圆，独立a/b，73状态含独立闭合点。复用前192曲线、384作业、28,032状态（FFT仅27,648个非闭合状态）。24个模型级submit.sh、384份TOML/作业脚本已生成并通过bash语法检查，保存checkpoint epoch/hash、split路径/hash和正式MAE/DTR引用hash。

16份共享输入recipe保存正式保留图的源hash、目标原子、正交几何和73状态身份。准备时检查源数组；完整无损压缩NPZ在未来显式submit时构造，避免当前无推理准备生成大量重复静态图。write_great_circle增加可选compression，默认ZIP_STORED不变。未载入模型；源码追踪得到的checkpoint content digest校验也只读。

正式提交和分析均必须提供K与平台区间，没有默认值。单材料单模型可用其submit.sh包装器；批量入口分别要求两个材料参数：

```text
spectral_s4.py submit --material MATERIAL --model RUN --K K --plateau-band START END --pilot
spectral_s4.py submit-all --K-cri3 K --plateau-cri3 START END --K-nibr2 K --plateau-nibr2 START END
spectral_s4.py analyze --material MATERIAL --model RUN --K K --plateau-band START END
```

以上是未来接口，本次没有执行。K限定0–35，平台限定含端点的1–35，排除Nyquist；错误参数先拒绝。准备manifest的参数仍为null。未来批量提交须有完整单模型试点分析的hash证明；参数在提交前记录，不允许分析时更换。配置/脚本/hash检查、checkpoint内容检查、独立a/b进程、按作业串联依赖、逐作业回执与锁支持失败后续交去重。可显式传入--after依赖已有作业，不修改其状态。推理provenance保存节点、job id、输入/配置/hash、checkpoint绑定和实际JAX设置。

## 复用边界

未来提交优先只读检查S3，再检查S2第一圈：材料、模型、checkpoint epoch/hash、目标原子、结构、路径、73角度网格、全部物理NPY payload、推理配置、XLA_FLAGS及完整a/b输出均匹配才复用。structure_id路由标签允许不同，按来源标签读取，不改来源。原始预测路径/hash进入S4 provenance。

当前实际检查记录在 `cpu-validation-20261008/reuse-validation.json`：NiBr2 S2的0° magmom payload与保留端点不相同，严格拒绝复用；CrI3 S2 a/b输出尚未完整。拒绝原因保留，不能把数值近似相同称为字节一致。S2仍可独立验证读取和谱计算接口，不需要通过S4复用门槛。S3若后来完成且通过全部校验，将可复用。

## results.csv 与S5

格式的精确CSV header位于 `s4-prepared/results-format.csv`；代码定义为spectral_s4.FIELDS。

| 字段组 | 内容 |
|---|---|
| 身份 | protocol_id、row_type、material、model_id、stage、budget、basis_type、absolute_basis_num、structure_id、path_id、partition |
| 参数与状态 | K、plateau_start/end、status/reason、detected、rho_status |
| 主指标 | E、rho_candidate、公开rho；聚合行保存各自CI上下界 |
| 诊断 | gamma及原因、closure_error_a/b、zero_repeat_difference、平台比与标记、前两阶能量占比 |
| 聚合/溯源 | curve_count、bootstrap次数/seed、checkpoint epoch/hash、validation_mae、dtr、历史引用hash |

每模型32个curve行（8曲线×4分区）和4个aggregate行。E/ρ候选按8曲线中位数、四结构cluster bootstrap（保留两路径），默认10,000次、seed42。任何不可用曲线使对应聚合不可用；不删除缺失曲线后取中位数。只有聚合E的95%CI下界>1才填公开ρ；否则ρ/CI留空，rho_candidate保留作内部诊断。曲线ρ也受同模型/分区检测门槛限制。γ与闭合等聚合诊断报告可用曲线中位数，γ的部分可用情况有明确标注，不能与完整E/ρ聚合混淆。

S5入口为 `code/evaluation/spectral_s5.py --output NEW_DIRECTORY`，正式模式要求完整24模型；自定义验证输入须显式--validation。不覆盖已有输出目录。它重新校验36行表及bootstrap聚合，拒绝伪造检测或将缺失ρ填成零。

输出models.csv、detectability.csv、paired-comparisons.csv、rank-correlations.csv、short-long.csv、provenance.json、results.md及near-target MAE–ρ PNG/SVG。模型比较按material×stage×budget；未检测者不排名或参与ρ Pareto，Pareto仅描述检测子集；差异解释查paired CI。Spearman使用检测子集且处理常量/不足样本。long–short按同材料/basis配对，报告ρ差、DTR差及方向一致性。配对CI未作多重比较校正，不宣称训练seed普适显著性。A2当前仅准备输入，不从S5相关性自动推导A2机制结论。

## CPU 验证结果

验证目录：`experiments/spectral-smoothness/cpu-validation-20261008/`。其中K=4、平台20–35仅为测试参数，不是正式参数选择。

| 验收项 | 结果 |
|---|---|
| 24模型/192曲线/384配置与脚本 | 完整，TOML和bash语法通过 |
| K/平台必填 | 3种缺失参数CLI调用在写入/提交前拒绝 |
| S4/S5集成测试 | 6/6通过：完整HDF5链路、检测限、缺失曲线、空分区/零噪声、复用拒绝、ρ校验 |
| 提交行为测试 | 2/2通过，全部模拟调度器：试点门槛、独立a/b依赖、回执去重、参数锁定 |
| 原有谱相关测试 | 38/38通过；日志tmp/s4s5-existing-spectral-tests-20261008.log |
| 合成端到端 | 3模型，S4→S5表图通过；2,336个合成HDF5保留且hash未变 |
| 真实S2 NiBr2 G96-long/256第一圈 | 146个a/b预测只读读取、四分区谱与曲线指标通过 |
| 真实S2其他模型 | 数据未完整，真实数据验证待完成；未等待或补推理 |
| 真实数据正式四结构聚合/S5 | 未执行；S2单曲线不能代替完整正式8曲线模型 |

完整合成流程入口 `code/evaluation/spectral_prep_validation.py --output NEW_DIRECTORY`。真实S2验证产物在验证目录s2-readonly下，原始预测仅引用路径/hash，没有修改S2分析状态或调用S2 writer/controller。验收记录acceptance.json与reuse-validation.json保存来源和上述边界。

当前结论仅为流水线准备与CPU验证通过，不产生正式模型光滑度排名。S1/S2/S3b按原安排继续运行。
