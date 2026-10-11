盘点能归因的昨天清理后新增文件约 81.6 GiB：最大的是 bs=1 重测约 37.1 GiB，其次是 CrI3 续训/fresh seed 等 checkpoint 约 34.8 GiB；这些解释不了 /share 约 205.6 GiB 的净下降，仍有约 123 GiB 未归因，不能硬说全部是本项目。wide followup 和 mechanism 已在 /tmp 统计完删除，旧 seed wide 和历史 CLI 不删；checkpoint-learning 源码不删，但当前 Cr point 已只保留审计样本，没有疑点描述中的全量 HDF5 堆积。新 wide 流程每模型 20 结构约留 CrI3 40.6 GiB、NiBr2 44.9 GiB（精简版加一份完整审计），原先保留全部原始输出分别约 75.4、85.0 GiB；已经边算边删的流程会因为新增精简版增加持久占用。精简版重算 DTR 和局域性分层 R² 均逐位相同；三项 pilot 完成，924 项比较差异全部为 0；三个 scratch 均已删除。

## 盘点：实际占用与最近新增要分开

开始 df：/share 387 GiB 可用，98%；inode 使用 30%。结束 df：374 GiB 可用，98%；inode 使用 30%，详见 df-end.txt。本任务新增精简版、完整审计输出和保留失败验证副本，也增加了持久占用。昨天记录可用 592.17 GiB，约下降 205.6 GiB。GB/GiB 不混算。

| 昨天清理后改变的目录 | 当前这些文件 GiB | 主要内容 |
| --- | --- | --- |
| experiments/bs1-test-remeasure-20261010 | 37.09 | 见清单；不删 |
| control/basis-seeds-followup-20261010-v1/seed-resumption-20261010 | 20.19 | checkpoint，必须保留 |
| control/basis-seeds-followup-20261010-v1/seed-fresh-20261011 | 12.26 | checkpoint，必须保留 |
| experiments/batch-dependence-20261010 | 4.88 | 见清单；不删 |
| results/summaries/basis-seeds-followup-20261010-v1 | 3.59 | 见清单；不删 |
| control/basis-seeds-followup-20261010-v1/training | 2.31 | checkpoint，必须保留 |
| control/basis-seeds-followup-20261010-v1/shared-training-cache | 0.75 | 见清单；不删 |
| control/github-sync/repository-reviewed | 0.24 | 见清单；不删 |
| experiments/magnetic-coverage-20261010-v1 | 0.17 | 见清单；不删 |

时间分界为昨日清理汇总的 2026-10-10 15:15:03（北京时间）。find -newermt 看最近 48 小时，另用 -newerct 捕捉 copy2 保留旧 mtime 的副本；这只能给改变文件的当前大小，不能把被覆盖文件的整份大小都当净增量。最近 48 小时 results 的原始 HDF5 有约 511 GiB，但大量在清理完成前就已存在，因此不能用它解释一天的增量。目录出生时间在 JuiceFS 上不可用。du 实际分配块以硬链接只计一次；文件数和时间分类另由 find 得到，Top30 的父子目录不叠加。

项目最初指定目录约 969 GiB，额外 experiments 约 241 GiB；/share/lws 一级约 1.22 TiB，项目之外仅十余 GiB 存量，其中时间分界后改动约 0.38 GiB。盘点没有从 /share 根目录递归。未归因差额可能涉及其它用户目录、共享盘并发写入、JuiceFS 计量/回收时差；本次没有证据把差额确定分给某项。要闭合这约 123 GiB，需要 /share 管理端按用户/时间的用量或昨日目录快照；当前目录尺寸不足以反推出精确净增量。

## 疑点逐一核实

| 目录/疑点 | GiB | 结论 |
| --- | --- | --- |
| checkpoint-learning points 模型副本 | 9.89 | params/states 每点复制；保护数据，本次不删 |
| checkpoint-learning points JAX 副本 | 1.36 | 每点 copytree；源码上限 1 TiB |
| checkpoint-learning 原始 HDF5 | 1.29 | 现状每 Cr point 只剩约一个结构/文件；未查到完整输出堆积 |
| checkpoint-learning 输入图 | 6.55 | combined 与 validation 图；必须保留 |
| checkpoint-learning /share TMPDIR | 3.54 | 运行环境/pycache，不能按 tmp 名称直接删 |
| basis followup runtime-model | 3.55 | 每模型/epoch params 副本；活动/排队任务依赖 |
| basis followup inference JAX | 0.062 | 材料共享目录，不是每结构整份复制 |
| seed fresh checkpoint（扫描时） | 12.42 | 仍增长；必须保留，7 个 long 仍运行 |
| seed resumption checkpoint | 20.19 | 原训练状态，必须保留 |
| 旧 training checkpoint | 2.31 | 原训练状态，必须保留 |
| code/CrI3/.jax_jit_cache | 0.030 | 符号链接最终指向 tmp/jax/CrI3 |
| fresh 训练共享缓存 | 0.784 | 实际脚本指向 shared-training-cache/，不是 code/CrI3 链接 |
| /share/lws/cache | 0.010 | 此次不是主要增长来源 |

共 16 个补训目标不等于 16 个同时运行：squeue-start.txt 保存运行/排队实况。源码里 long 每 33 epoch 保存周期 checkpoint；本次未删除、不移动、不去重、不重训任何 checkpoint。checkpoint-learning 的外部 cleanup_completed_inference.py 确实只处理 NiBr2，但当前 CrI3 的只留样本现状由实际文件盘点确认；未猜测是谁删除的。

## 脚本与新版本

scripts-audit.csv 保存指定八个入口及关联脚本的行号证据，扩展扫描包含 experiments 的推理脚本。指定入口已逐个读源码；扩展历史分支的自动筛查不是每分支都已实跑。旧任务仍读取旧脚本和计划，任何原脚本没有覆盖。

| 旧入口 | 新入口 | 变化 |
| --- | --- | --- |
| se-taylor-wide task、basis wide、seed wide | wide-slim.py | 保持原方向与拟合；增加 compact/回执/失败保留；runtime-model 只在 scratch |
| checkpoint-learning task + sbatch | checkpoint-task-slim.py、checkpoint-point-slim.sh | Cr DTR+MAE 立即统计；Ni spectrum_one+aggregate 的完整统计先做完再删 |
| basis mechanism | mechanism-slim.py | 保持本征谱/Huber attribution；公共生命周期与 compact |
| basis_size_infer / capacity / a3 | 对应 *-slim.py，共用 formal-infer-slim.py | 必须提供正式 combined manifest，不能裸推理后无统计删文件 |
| bs1-test-remeasure | bs1-remeasure-slim.py | 保留原 fp32/bs/尾批/ordered sampler/MAE；新任务生命周期与精简归档 |

公共模块 storage_slim.py：新分配唯一 scratch，记录 ownership token；设置 TMPDIR、pycache、原始 HDF5、新输入图在 scratch；只复制指定 epoch 至 scratch（原 checkpoint SHA256 验证不变），已有输入图用符号链接；共享 cache 上限 8 GiB，不逐任务 copytree。成功后验证统计文件、complex128 精简文件与 hash，再保存完整回执，rmtree 只针对 ownership 对应的本任务目录，绝不跟随目录链接。失败持久复制到本目录 failed/ 并保留本地原件；SIGTERM/SIGINT 尝试走保留路径，SIGKILL/节点故障无法保证拷出，需要作业启动前回收失败 scratch 的人工流程。

为优先遵守“新文件只写本目录”，失败/fallback 使用本目录 failed/ 和 scratch/，没有在项目 tmp/storage-slim-20261011 新建文件。站点 sbatch 强制将调度 stdout/stderr 放 /share/lws/slurm；应用日志显式重定向回本目录，站点生成的日志原样保留。

只改造未来入口，不自动生成/提交全量计划，不修改旧 sbatch。Ni checkpoint、mechanism 和历史 formal CLI 新入口已解析语法且沿用原统计源码。另用原有 400 结构谱验证 Ni 单点聚合的 2,976 项统计，最大差异 1.67e-15，浮点内存布局/单列切片引入末位舍入，未改拟合定义；这不是 Ni 新推理 pilot。本次数值重推理 pilot 只覆盖两种 wide 和 Cr checkpoint，不能宣称其余完整分支已经验证。新增 bs1-remeasure-slim.py 为这个大户保留原 fp32/complex64、批次顺序/尾批及原 MAE 定义；原 complex64 无损提升成 complex128 保存，不能凭空恢复 fp64 预测精度。该分支尚未做重推理 pilot；本次原任务和原结果不改。

## /tmp、pilot 与数据保护

计算节点 qdd10nb24a10g1：/tmp 为 /dev/sda2 上的 ext4，探针可用 83.7 GiB；/share 为 JuiceFS，确为不同文件系统，不是网络 /tmp，也不是 tmpfs。pilot CPU 4 核、32 GiB 内存、没有申请 GPU。预测原始峰值 wide CrI3 3.77 GiB、NiBr2 4.25 GiB；另需输入图、模型、pycache 空间。代码为 wide 预留 12 GiB、checkpoint 16 GiB，加 2 GiB 余量；本地类型或容量不满足就 fallback。本次只核验这一个节点，未来任务逐节点再判断，不泛化到全部计算节点。

三项 pilot 完成，924 项比较差异全部为 0；三个 scratch 均已删除。

results.md 的结论以本次生成的回执为依据，未完成分支明示。checkpoint point 的旧 DTR-details.csv 使用原 score 的 .9e 格式，逐项相等只验证到旧 CSV 保存的精度；旧全量 HDF5 已不在，无法追溯被舍去的小数位。wide CSV 和 MAE 保留完整浮点表示。preservation-check.json 保存开始与结束 HANDOFF、pilot checkpoint 每个文件、输入图/manifest、旧 CSV 的 SHA256。compact-preservation.json 另保护审计输出与局域性旧数据。lifecycle-validation.json 验证外部链接目标不变、成功 scratch 删除、故意失败 scratch 和持久副本都保留。本次没有删任何已有文件；第一次精简验证的失败产物也全部保留。

## 精简矩阵元与未来盘占用

| 材料 | 本次 wide 原始 GiB/结构 | 精简 GiB/结构 | 精简/原始 |
| --- | --- | --- | --- |
| CrI3 | 3.768 | 1.843 | 48.91% |
| NiBr2 | 4.252 | 2.034 | 47.83% |

| 评估规模 | 全留原始 GiB | 精简+完整审计 GiB | 节省 |
| --- | --- | --- | --- |
| CrI3，20 结构/模型 | 75.35 | 40.63 | 46.1% |
| NiBr2，20 结构/模型 | 85.05 | 44.93 | 47.2% |

一次单模型 wide 评估（20 结构）的持久占用估计是 CrI3 40.63 GiB、NiBr2 44.93 GiB，包含精简矩阵和一个结构的完整原始审计输出。这里的 2.2 TiB 不是单模型评估需求，也不是已分配空间或未来尚待执行任务的净新增量：它把现有 basis 计划中的 CrI3 16 个模型/检查点位置和 NiBr2 36 个位置全部算了一遍，共 52×20=1,040 个结构任务，包含已有评估和轨迹检查点位置。

按本次每材料一个结构的实测尺寸外推，CrI3 16×20 的精简版约 589.74 GiB，审计约 60.28 GiB，共 650.02 GiB；NiBr2 36×20 的精简版约 1464.47 GiB，审计约 153.08 GiB，共 1617.55 GiB；两者合计 2267.57 GiB（2.214 TiB）。这只是整份计划全部保留的假设总量，不能用它代表“一次评估需要 2.2 T”。若只算 16 个 CrI3 模型则约 650 GiB；实际新增量须另按以后新提交的任务数计算。共享 cache 上限另为 8 GiB，CSV/回执另计。结构尺寸变化会改变外推值。

精简文件仍约 2 GiB/结构，是因为 CrI3/NiBr2 分别保留 195/219 个状态，每状态约 67 万个 complex128 元素；canonical 筛选在本次实测中约减半，并没有把矩阵压到很小。已有 wide 流程统计后删除原始矩阵，因此新增精简版会增加它的持久占用；表中“节省”只相对于保留全部原始 HDF5。另一个 se wide 计划的 20 模型×20 结构若全部保留，按 CrI3 样本外推约 813 GiB，原始全留约 1507 GiB；同样不是未来任务的净新增量。

精简文件每结构一个 np.savez_compressed：complex128 状态矩阵；state_id 和原 manifest records_json；edge_index/edge_key、每元素边与原布局槽索引、shape_mask/mask/canonical；额外保存 edge_attr、x、pos、lattice、每状态 magmom。只存 edge_index/edge_key 无法算实空间最小镜像距离，所以补几何与磁矩；原 record 的 target_index/atom 可恢复目标原子。complex128 数据无量化，不改统计定义。审计结构 CrI3=20_7、NiBr2=181；CrI3 新 wide 不含 20_7，固定字典序第一 10_9。按每模型/epoch 保留结构全部原始扰动状态及所有 HDF5，而非仅 zero。

正式审计 21 状态：CrI3 438,273,192→214,106,716 B（48.85%），NiBr2 443,271,528→210,450,238 B（47.48%）。compact-validation.csv 的 50 项 full/layer 对照最大差异 0；compact-locality-restored.csv 另完全不读输入图/HDF5，只从 compact 恢复 38 项局域性分层 R²，最大差异 0。pilot-compact-recomputed.csv 用删去 scratch 后的 wide compact 重算全部方向，见该验证回执。

## 完全不写 HDF5：可行，但本次不实施

T5 的证据要准确说：相对差约 2.96e-16–2.98e-16；最大绝对差约 2.84e-14，不能把“3e-16 相对差”说成逐元素绝对差。捕获 _predict 的原始数组尚未对称化时，和最终 CLI 的相对差会到 3.6e-5/4.9e-3，直接统计会改变科学量。

可用现有 Python 包运行 CLI，然后在版本固定的 get_inferencer 返回对象上捕获最终 _write_target_to_disk(target,batch) 的输入，保持完整 target_symmetrize/gauge/reshape 流程；或复用 NNX 的 graphdef/state、nnx.merge、infer_model、infer_loader 和 jax.jit(_predict) 入口。实际加密模块路径在 batch-dependence 的 infer.py 中已有，属于版本相关符号，不修改/反编译 DeepH。T5 的 nnx.capture/方法 tap 是诊断手段，正式不落盘只需要最终预测数组，不必保存所有中间层。

每 wide 结构可省原始 HDF5 写与再读约 3.77/4.25 GiB（整个 raw 生命周期至少约 7.54/8.50 GiB IO，当前还会 hash 再读）；持久 compact+审计空间并不会继续下降。非审计结构仍需写精简版约 1.84/2.03 GiB；审计结构还需要完整原始输出，因此不能绝对零落盘。无 HDF5 的状态没有实际原文件 SHA256，回执必须改为明确的 packed 数组 bytes/hash schema，不能伪称文件 hash。

风险：内部符号/调用签名随加密包版本变化；最终 symmetrize、padding、edge 排序和 orbital packing 不能漏；训练 bs、体系规模、输入 dtype、diffusion_iterations 与原协议必须一致，不能为了省盘改变批次；一次全结构堆叠会占内存，应流式按结构。每新材料/模型类型/协议上线前要对同 epoch、同 manifest、同设备、相同批次顺序/尾批/体系大小做 CLI 与进程内最终 complex 数组逐元素、各方向残差、MAE、本征谱/Huber（适用时）对照，并测试零重复、失败保留、审计写出、layout 与 dtype、checkpoint/hash 不变。T5 单模型小结构证据不能替代所有协议验收。

## 只列不删的建议与局限

| 候选 | GiB | 条件 |
| --- | --- | --- |
| checkpoint point模型副本 | 9.89 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |
| checkpoint point缓存副本 | 1.36 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |
| results/summaries/checkpoint-learning-20261010-v1/tmp | 3.54 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |
| basis runtime-model副本 | 3.55 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |
| results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs | 227.42 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |
| experiments/bs1-test-remeasure-20261010/jobs | 14.54 | 见 cleanup-candidates.csv；checkpoint 副本仍受保护、活动依赖优先 |

以上是候选当前占用，不能相加声称全部可以马上释放。原始输出必须先确认分析覆盖完整、导出精简版、按模型保留全部审计结构；目录仅有 summary 不够。运行/排队 basis runtime-model、cache、输入一律保留。checkpoint/训练状态/配置/split/日志/输入图/结果与文档全部未删除。本任务失败验证、旧失败的精简验证副本也保留；不会用“这是我生成的缓存”覆盖用户“本次不删已有文件”的要求。

关键限制：未归因约 123 GiB；新增主户 bs1-test-remeasure 的 adapter 未做重推理 pilot；mechanism/Ni checkpoint/formal CLI 新分支未全量 pilot；shared cache 8 GiB 是 JAX 配置上限，未做每文件系统 quota；节点突死无法保证失败原件已经拷回。这些均不能标记成完成验收。

最终核验：preservation-check.json 状态 final、all_unchanged=true。主要 pilot 保护文件 100 个，额外原审计/局域性输入 51 个，原脚本/活动 sbatch 29 个（清单有重叠，不能直接相加）；始末 SHA256 均相同。checkpoint point 原始输出 280 份，精简文件 196 个结构，5.410→2.814 GiB（52.01%），另完整审计 22 份保留。三项 CPU pilot 作业 18639 COMPLETED、ExitCode=0:0；文件系统探针 18637 同样成功，不占 GPU。
