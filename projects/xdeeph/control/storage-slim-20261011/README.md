# 新任务入口

所有路径都在本目录；旧脚本和旧计划不改。Python 用项目 deeph 环境，设置 `PYTHONDONTWRITEBYTECODE=1`。

- `wide-slim.py se CrI3 INDEX`：se-taylor-wide 新任务。
- `wide-slim.py basis CrI3|NiBr2 INDEX`：basis followup 新任务，读取原任务和模型计划；可通过原有 BASIS_MODELS_PLAN 指定另一份计划。
- `wide-slim.py seed CrI3 INDEX`：dtr-seed-variance wide 新任务。
- `checkpoint-task-slim.py INDEX`：checkpoint-learning 新任务。CrI3 沿用 DTR 和 MAE。NiBr2 在本任务内完成旧 spectrum_one 的全部 400 结构统计后才删除；每点独立保存谱与 attribution，不能把新输出路径塞回旧 22-point 聚合计划。
- `mechanism-slim.py task INDEX`：使用已完成的 DFT sensitivity 输入，沿用原来的本征谱、Huber 和 attribution 统计。
- `basis-size-infer-slim.py`、`capacity-infer-runtime-slim.py`、`a3-fp64-slim.py`：新 CLI 用法为 CONFIG MANIFEST MODEL_ID，必须提供 combined_graph/combined_records 的正式 fp64 manifest，裸 CLI 不会猜统计协议。共用 formal-infer-slim.py。

新任务的结果默认写入 new-results/。任务 ID 已有结果时直接拒绝覆盖；重试应使用新的目录。本次只提交 pilot 和本地文件系统探针，不提交完整评估阵列，不改变任何旧任务。

storage_slim.py 统一管理模型临时副本、缓存、配置、原始输出 SHA256、精简文件、审计样本与安全清理。共享 JAX cache 上限 8 GiB。只复制选定 epoch 至本任务 scratch，不复制到 /share runtime-model。已有输入图用只读用途的目录符号链接；新生成的 NiBr2 输入图在 scratch。

为严格遵守“新文件只写本目录”，持久失败副本在本目录 failed/，本地不足时 fallback 在本目录 scratch/；没有使用项目 tmp/storage-slim-20261011。失败保留本地原件且持久复制，禁止失败后删除。Slurm 站点强制把 stdout/stderr 放 /share/lws/slurm，应用日志主动写回本目录；站点创建的日志不删除。

精简 NPZ：complex128 data[state, element]；完整 records_json/state_id/magmom；原布局索引 layout_flat_index、element_edge_index、element_slot_index；edge_index/edge_key/edge_attr/x/pos/lattice/shape_mask/mask/canonical。读取 allow_pickle=False。矩阵元索引顺序严格同 w.masked。可恢复按边、图跳数、最小镜像距离、目标原子、磁矩实际位移和元素种类的分层。保留结构元数据是必要补充，只有 edge_index/edge_key 不够算实空间距离。

审计结构：CrI3=20_7，NiBr2=181；CrI3 新 wide 列表没有 20_7，固定字典序第一 10_9。每个模型/epoch 保留审计结构的全部预测和对称化 HDF5，不只保留 zero。

pilot-comparison.csv 与 compact-validation.csv 是数值验收证据。mechanism、NiBr2 400-state checkpoint 和历史 formal CLI 新入口若未实跑，results.md 会明确标记，不把语法检查当作数值验证。

新增 bs1-remeasure-slim.py MANIFEST JOB_NAME：保留 original fp32、任意原 bs、ordered sampler 和尾批、原 MAE 定义。该独立分支未做重推理 pilot；compact 的 complex64 仅无损转 complex128，不代表重测成 fp64。
