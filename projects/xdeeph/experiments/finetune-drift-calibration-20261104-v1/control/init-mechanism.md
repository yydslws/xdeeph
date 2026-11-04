支持原生 continued 续训配置；new_optimizer=true 声明重新初始化优化器并使用新 optimizer/scheduler 配置。尚待本机原生执行验证，不将配置存在等同于实测加载成功。

只读检查 `deeph train --help`：提供 `--resume PATH`（Resume from checkpoint directory）和 `--dry-run`。配置资源有独立的 `[process.train.continued]`：enable、new_training_data、new_optimizer、previous_output_dir、load_model_type=best/latest、load_model_epoch（仅 latest 有效，-1 为最新）。本任务用显式配置而非含糊的 --resume 默认值。

加载 params 且重置优化器的原生配置：enable=true，new_training_data=false，new_optimizer=true，previous_output_dir 指向原输出记录，load_model_type=latest，load_model_epoch=1246。optimizer.init_learning_rate 和 scheduler 使用新的配置。普通续训可用 new_optimizer=false 延续原状态。

参考 experiments/batch-dependence-20261010/prepare.py 第57–79行及 T6/*/config.toml：inputs/resume/graph 是原图链接；previous_output_dir 指向含 model 与 split 的记录，原 split 保留。T6 原记录为 new_optimizer=false、max_epoch=0 的零更新初始化，并发现原配置覆盖 batch_size/sampler/edge_budget；它不能证明 new_optimizer=true 的实测行为。其 resume_probe.py 对运行时函数做替换；本任务不复用此探测方式，不修改或绕过加密 deepx 包，仅调用原生 CLI 与读取公开配置、原生输出。

本次保持原 fp32 训练、bs1、Muon、300/100/100 split、完整 dataloader、模型和损失。学习率基准采用原训练最后实记 epoch1322 的 0.00025 × 0.0009441557340323925 = 2.3603893350809813e-7，而非未达到的余弦渐近值 2.5e-8；三组固定学习率由原 warmup_cosine_decay 的 init/end scale=1、warmup_steps=0 实现。epoch1246 自身实记 LR=3.5243963357061148e-6，仅供区分。每组新优化器20 epoch，每5 epoch保存；须核实原生 local/global epoch计数后再确认完成。

加载门槛预先约定：第一个续训 epoch 的 Val-Loss 必须在1246实记 2.916450e-5 的 [0.1,10] 倍内且远低于原随机初始化 epoch1 的0.2047593；超过即停，不继续解释漂移。若原生初始化失败也停止并报告。

原生首次执行31598在 _check_model_config 抛 KeyError: vr_focus_size；尚未到权重恢复/训练。已有T6同样缺字段但曾用运行时替换，本任务不采用。兼容重试只复制1246 params/states、variables、split与train.toml到本实验 initialization/epoch1246，逐文件hash一致；仅新旧两份配置显式补上项目既有默认 vr_focus_size=256。输入graph采用新实验下路径别名，底层图不变，确保原生默认JAX缓存也写入新实验。加密包及其运行时函数不改。若此原生配置方案不可用即停。

兼容副本原生执行31599已通过旧配置检查；原生日志明确记录 initial learning rate=2.3603893350809812e-7、起止scale=1、warmup=0，并确认“loading the latest model”“using the origin training dataset, and applying new optimizer”。三组实际训练为31599、31600、31601；加载首轮loss由31602和各组watch_train.py守卫。新优化器状态还将用保存checkpoint中的step/count验证，不能仅凭配置开关代替。

三组原生新epoch1均通过加载门槛：1× Val-Loss=2.893615e-5，3×=2.896627e-5，10×=2.906021e-5；相对1246日志2.916450e-5接近1倍，而非原随机初始0.2047593。新epoch从1开始、scale=1，证明此开关下轮数/调度从头计数；后续仍核对保存states计数。

原生重置优化器已获得状态树证据：三组epoch5的Adam count、Muon count与独立调度计数均为1500=5×300，未延续1246 epoch的更新计数。证据见epoch5-optimizer-reset.json。原生另会自动保存epoch1，全部保留；正式标定仍使用5/10/15/20四点。
