只读检查结论：当前配置没有可直接填写的“Ni d onsite 权重 / Br p onsite 权重”。不能据此说 DeepH 完全没有加权 loss：安装版本 1.3.2 的合法枚举包含 mae、mse、weighted_mae、ext_weighted_mae、equiv_mae、huber，但模板没有提供元素、onsite/hopping 或轨道块权重映射。Python 实现经过 Pyarmor 加密，不能从这些名字确认具体权重规则；本轮不改 DeepH，也不把未证实的类型当成可用的局部权重接口。

实际 G96 long 的 train.toml：process.train.loss.type="mae"；energy_schedule=[[0,1.0]]、force_schedule=[[0,10.0]]、stress_schedule=[[0,0.0]]。另外 scheduler.monitor_train_loss_only=false；optimizer 中 muon_weight、muon_adamw_weight 是优化器选项，不是 Ni/Br loss 权重。安装模板另有 latent_betas（默认 [0.3,0.3]），原训练保存配置没有该项。energy/force/stress 的名称也不能当成 Hamiltonian 元素块权重。

检查证据：train-loss-options.json、CONFIG_TRAIN_VALID.toml.loss.json、CONFIG_TRAIN_DEFAULT.toml.loss.json；deeph-help.txt、deeph-train-help.txt、deeph-graph-help.txt。deeph train 的 CLI 只有 CONFIG、--resume、--dry-run、--help，没有局部 loss 权重 flag。项目原 G96 long config.toml 和 fp64 followup G96 long seed42 config.toml 均使用 mae，没有元素/onsite/轨道权重。

不改 DeepH 的可行变通：在一份全新的训练图中，选 edge_key 的 R=(0,0,0)、i=j 的 onsite，用原来的轨道顺序和 spin 排列，把 Ni 完整 d×d（两自旋及自旋交叉，共10×10）与 Br 完整 p×p（两套径向p及其交叉、两自旋，共12×12）的 H 标签同时乘正数 w。训练得到的是缩放后的 H'，推理后只对同一位置的预测块除以 w，再计算物理量。其余标签不缩放，overlap、磁矩、原子位置、edge_key、mask、shape_mask 和原子轨道元数据不变。

数学上，对解码后物理预测 f=P^-1 f'，|f'-w y|=w|f-y|，所以该块的物理单位 MAE 被加权。注意：神经网络直接拟合 f'，参数化、梯度尺度与共享输出容量也改变；这不是在原参数化上只加一个权重的严格等价训练，不能保证改善。w 必须是每个完整旋转封闭子空间的标量，不能只乘某几个 m 轨道、只乘对角，或只乘一个自旋。Ni d 和 Br 两套完整 p 各自构成旋转不混入其他 l 的子空间；该投影与空间及自旋旋转对易，保留等变性、Hermiticity、反演和时间反演变换。spinful 完整块一起缩放，避免破坏自旋约束。

需要的数据文件：复制 datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz 为隔离新图，仅修改各结构 label.npy 内选中的完整块。train/validation/test 必须采用一致标签缩放（本图含原500结构），原 dataset_split.json 仅复制到新目录、结构ID不变。数据源路径 code/NiBr2/graph 若与 datasets 路径为别名，仍使用新输入目录，不能覆盖旧图或原始DFT。NPZ 字段、dtype、shape、mask和压缩格式保持不变；不要新增未知 loss 字段或依靠 mask 改变监督。保存 transform manifest，记录 w、原图SHA256、轨道索引、匹配 onsite 的规则；推理后解码规则和物理单位验证 MAE 必须一同保存。当前小块不是完整训练图，不能直接拿本轮小块训练。本轮不生成或修改这些数据。

建议方案（未执行）：先用一个 w=2 的正数做诊断，再视实际物理单位验证误差决定是否尝试 w=4。Ni_d_w 与 Br_p_w 可单独设置，必须在外部图变换/解码 manifest 中说明；DeepH train.toml 内仍 type="mae"。复制原 G96 long config.toml 到新实验，改 data.inputs_dir、data.outputs_dir、data.split.dataset_split_json 到隔离位置；保留 Gaussian96、N3、diffusion_iterations=2、原 optimizer/scheduler 和随机种子，batch_size 必须保持1，wcd_decay_steps=202000。max_epoch=3000 不能直接无条件训练3000轮：复用原202000-step预算的终止流程（实际约662轮），不能让新任务覆盖旧训练。新训练需单独确认资源与提交，本轮没有训练或提交作业。原训练为fp32；若改fp64，时长不沿用fp32估计。

原 G96 long 日志从2026-09-30 11:54:04到23:12:01，单GPU约11小时18分（11.30 GPU小时），末轮约55–63秒。缩放标签不改图尺寸/网络规模，单个相同硬件fp32 long重训粗估11–14 GPU小时（包含编译和运行浮动，不是保证）；两个w约22–28 GPU小时。fp64、不同GPU或新的编译配置需另估。对比应使用原split、相同budget/seed，并在除w后的物理H上评价 onsite MAE 与 J，不能用缩放后 loss 直接和旧MAE比较。
