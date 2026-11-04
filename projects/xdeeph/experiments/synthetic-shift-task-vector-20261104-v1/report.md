第 1 关：未执行（前置技术检查停止）；第 2 关：未执行。

2026-11-05 停止于轨道定义核实，尚未复制图、修改标签、构建模型、训练或推理；未提交 Slurm 作业。没有关卡评估结果，不作正面或负面科学判定。

现有解码代码 `code/evaluation/physical_consistency.py:decode_graph_labels` 明确图标签顺序为 `(spin_row, spin_col, spatial_row, spatial_col)`，解码后为原子内自旋优先矩阵。`experiments/ni3d-onsite-shift-20261012-v1/control/worker.py:init` 按 `layer-definitions.json` 的轨道标签选择空间索引，再合并 `ix` 与 `ix+n`，没有按枚举顺序猜测。

|目标|空间索引（从 0 开始）|含双自旋的完整块|任务要求|
|---|---|---|---|
|Ni d|9–13|10×10，迹 / 10|一致|
|Br p|3–8（两套径向 p 函数）|12×12，迹 / 12|指定 6×6，迹 / 6，冲突|

Br 共 19 个空间轨道，两套 p 各有 3 个空间轨道；旧实现的逐径向 Br p 块才是各自 6×6。任务未指定选哪套径向函数，不能自行选取或把“完整 Br p”改成 12×12。依照任务边界“遇到上述规则未覆盖的情况，停止并报告，不要自行修改协议”，本实验停止。

只读记录脚本读取图中的对象类型轨道元数据时另收到 `ValueError: Object arrays cannot be loaded when allow_pickle=False`；未重试、未追加诊断。上述轨道定义证据来自已读取的现有解码实现及 `experiments/j-error-decomposition-20261012-v2/layer-definitions.json`，未声称已完成原图逐结构标签校验。

原图大小 5,066,867,536 bytes（4.7188881189 GiB），一份复制低于 20 GiB；第二关两份约 9.4377762377 GiB。未执行复制。原 train.toml 的调度峰值 lr_peak=0.00025；对应三档固定学习率为 2.5e-6、7.5e-6、2.5e-5；均未执行。

|第 1 关项目|结果|
|---|---|
|学习率档位、拟合 epoch、τ_N 范数与余弦|未执行|
|λ 缩放、Ni d 平移、目标标签 H MAE|未执行|
|λ vs Ni d 平移附图|无评估数值，未生成|

未开展模型评估，因此未冻结评估判据或生成 predeclared.md；恢复任务时须先明确 Br p 定义，并在任何对应关卡评估前冻结判据及 SHA256。未运行 DFT，未评估冻结 J，未修改 methods/ 或已有实验目录。

原始 checkpoint params/states、配置、split、训练日志、原图以及所用报告/解码依据共 36 个文件，前后 SHA256 全部一致；见 `control/source-sha256-before.json`、`control/source-sha256-after.json`、`control/source-protection-check.json`。空间与核实证据见 `control/preflight.json`。未提交作业，故无 submission-*.json。

人造在位平移不等于真实 DFT+U，本实验只检验方法机制；本次尚无机制检验结果。
