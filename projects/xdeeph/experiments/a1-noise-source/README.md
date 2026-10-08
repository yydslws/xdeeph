# A1 零重复噪声来源

只执行 A1（N0–N6）与 N0 实测 σ 对 A0 的校准；不训练、不修改旧结果，不启动 A2 或完整 S2。
五模型、指定结构、checkpoint、输入 hash 和全部设置见 manifest.json。
N0 每模型覆盖全部四个正式结构，各十份字节相同的物理输入；其他设置在 CrI3 20_7 / NiBr2 256 重复十份。
结构 ID 是输出路由元数据，复制时变化；逐字段字节校验将其与物理张量分开。
N1 使用同一个单记录图（包含完全相同的 structure_id）启动十个独立进程。
N2 在当前修补版默认 XLA_FLAGS 上追加 deterministic_ops；N3 采用已确认受支持的 fp64 并启用 JAX_ENABLE_X64；N4 使用 CPU。
N5 为 diffusion_iterations 1/2/4 × symmetrize 关/开；N6 为 edge_budget 4096/16384 与 batch_size 2/4。
NiBr2 额外保存 0°、360°、复制 0° 的伪 360° 各十份默认推理，供闭合诊断共用。
噪声报告使用全部 45 个重复对的相对差均值/最大值及最大绝对差；σ 使用十重复复数逐元素样本方差（ddof=1）。
原始 HDF5、逐元素标准差、运行环境、JAX 配置、节点和 job id 全部保留。
N0 实测 σ 与历史 R 的组合属于跨运行校准，不自动代表历史运行的真实噪声；与原近似并列展示。
找不到或无法运行的设置保留失败日志与原因，不伪造十次成功或低噪声结论。

## 执行与验收

本次用户调整优先于附加文档中的其他任务安排：加入 NiBr2 G160-long，只完成 A1 与指定的 A0 校准、输入闭合检查。源计划文件及 SHA256 见 source-plan-evidence.json。
协议为 a1-noise-source-v1；共 78 个设置实例，若全部成功应保留 990 份原始预测；不支持的设置保留失败日志，不计作成功重复。
GPU 默认运行使用 deeph-xlafix 和 task-private JAX cache，保留训练环境；默认 XLA_FLAGS 为 --xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false，random_seed=42。
单模型、单结构 CPU pilot 通过后提交其余设置；CPU 作业均在原节点完成，GPU 尚未启动时迁至同为 RTX 5090 的空闲节点 qdd10nb24a04g1，记录在 gpu-node-amendment.json 与 hardware-verification.json。
N6 保持 by_structure sampler，batch_size 2/4 检查批处理及末批 padding；edge_budget 4096/16384 作为配置对照，在此 sampler 下可能不生效。
低噪声候选要求指定结构的 full_canonical、onsite、hopping 三分区最大相对重复差均≤10⁻⁶；同时报告相对 N0 的平均输出偏移，重复性不能保证设置间平均输出相同。
score.unpack 只新增 check_hermitian 关键字参数，默认检查不变；N5 关闭 symmetrize 时才显式关闭 Hermitian 断言。初始实现与 manifest 原件保留，版本原因记录在 manifest.json。
最终入口：code/evaluation/smoothness/noise_source_finalize.py --watch；逐模型设置保留 config、日志、provenance、原始 HDF5、hash 和逐元素 std/mean。
最终汇总在 results/summaries/a1-noise-source/：noise.csv、a0-calibration.csv、closure.csv、cross-setting-means.csv、runtime-verification.json、raw-retention-inventory.json、failure-diagnostics.json、final-models.csv、final-acceptance.json、results.md。
A0 使用历史 R 与本次结构对应的 N0 σ：R_noise=σ√projection_factor；σ=0 时比值未定义。旧近似最大差值存在选择偏差，新校准也受十次有限重复、跨运行、噪声独立性及平稳性假设限制，不以阈值单独认定物理信号。

逐元素方差先减去第一份预测，再以 complex128 求 ddof=1 样本方差，避免相同 fp64 输出的均值累加误差产生假 σ；该平移不改变方差定义。修订前实现、manifest、测试均保留，新增两项 fp64 方差测试，8 项统计/输入/加载测试通过。

## 2026-10-08 CPU 配置准备与输入复核

本次仅准备，不运行推理或提交作业。独立目录 `cpu-prep-20261008/` 保存五模型 × 15设置变体；N1每模型十个独立进程配置，共120份可解析TOML，及逐进程environment.json/environment.sh。N0复用四结构各十重复输入，N1单记录，其他设置单结构十重复。

普通deeph与patched deeph-xlafix均为deepx-pack 1.3.2；CONFIG_INFER_VALID.toml第5行明确接受fp64。fp64-source-evidence.json保存配置、默认文件、分发版本及相关源码文件的路径/hash。Python实现经Pyarmor保护，无法只读追踪内部dtype转换；配置支持不等于本次已验证实际complex128输出。本次没有新增实际精度结论，N3同时准备JAX_ENABLE_X64=1。

N2在patched默认XLA_FLAGS后追加deterministic_ops；N4配置cpu*1并设置JAX_PLATFORMS=cpu、CUDA_VISIBLE_DEVICES为空；N5仅诊断；N6保持by_structure，edge_budget可能不生效，不能据此证明by_edge padding。已有失败设置的只读快照保存在preparation.json，未改历史状态。GPU设置的环境文件只作为未来配置，不在本次source或执行。

重新读取CrI3四正式结构的zero-a/b/c，逐对比较全部字段的NPY payload、dtype、shape、SHA256。全部物理字段逐字节一致；structure_id包含a/b/c不同路由标签，因此整条记录不一致。详见cri3-zero-byte-audit.json。本次读取的是保存的输入图，不是预测。

验收：120份配置的precision/device/diffusion/symmetrize/edge_budget/batch_size与定义逐项匹配；四结构物理字段字节校验通过；未修改训练环境、模型、旧预测或HANDOFF。
