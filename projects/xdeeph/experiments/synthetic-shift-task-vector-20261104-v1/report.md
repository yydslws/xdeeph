第 1 关：未执行（前置技术检查停止）；第 2 关：未执行。

2026-11-05 已按用户修正，将“定义修正 1”及两关完整判据写入 `control/predeclared.md`，未记录预声明 SHA256。Br p 定义冲突已解决：采用两套 p 径向函数、两个自旋的完整 12×12 块，P 的 12 个对角元各加 0.010 eV，平移取迹 / 12；Ni d 定义不变。

按授权，对上次失败的只读轨道元数据读取原样重试一次，仍失败：

```text
ValueError: Object arrays cannot be loaded when allow_pickle=False
```

重试保持同一原图、同一 ZIP 成员选择及 `np.load(..., allow_pickle=False)`，未改读取参数、未诊断、未再次重试。原始失败记录脚本保留于 `control/record_preflight.py`；本次唯一重试的脚本、结果及堆栈分别见 `control/retry_metadata_once.py`、`control/metadata-retry-once.json`、`control/metadata-retry-once-traceback.txt`。

依照用户修正第 3 条“仍失败则停止并报告，不诊断”，在图复制及第 1 关开始前停止。未复制图、未修改标签、未构建或训练模型、未推理、未提交 Slurm。没有关卡评估结果，不作正面或负面科学判定；无 submission-*.json。

|第 1 关交付项|结果|
|---|---|
|学习率档位、拟合 epoch、τ_N 范数与余弦|未执行|
|各 λ 的 Ni d 平移、理想值、相对偏差、验证 H MAE|未执行|
|λ vs Ni d 平移附图|无评估数值，未生成|

原 train.toml 的调度峰值 lr_peak=0.00025，对应三档学习率为 2.5e-6、7.5e-6、2.5e-5，均未执行。已完成的空间估算见 `control/preflight.json`：一份原图 5,066,867,536 bytes，低于 20 GiB；没有发生复制。

原始 checkpoint params/states、配置、split、训练日志、原图以及所用报告/解码依据共 36 个保护文件，起始至本次停止后的 SHA256 全部一致。见 `control/source-sha256-before.json`、`control/source-sha256-after-retry.json`、`control/source-protection-check-after-retry.json`。旧停止记录与 hash 文件保留，没有改写。

未运行 DFT，未评估冻结 J，未修改 methods/ 或已有实验目录。人造在位平移不等于真实 DFT+U，本实验只检验方法机制；本次尚无机制检验结果。
