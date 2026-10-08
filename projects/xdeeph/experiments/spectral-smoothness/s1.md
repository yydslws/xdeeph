# S1：旧 full_rotation 预测可用性检查

检查时间：2026-10-08T19:41:06.793356+08:00（Asia/Shanghai）。

状态：**skipped — raw_full_rotation_predictions_not_found**。
已读取附件方案 `/share/lws/.codex/attachments/3f463528-c48a-4d1c-9e5c-02d286224a9d/SPECTRAL_SMOOTHNESS_PLAN.md`，本次以用户要求为准：原始预测不在就记录并停止，
N 留空，不估计噪声平台，不运行推理，也不启动 S2。

| 材料 | 期望 short 模型数 | 现存历史标量结果模型数 | 原始 HDF5/NPY/NPZ | manifest 图缓存 | jobs 目录 | S1 状态 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| CrI3 | 6 | 6 | 0 | 不存在 | 不存在 | 跳过 |
| NiBr2 | 6 | 5 | 0 | 不存在 | 不存在 | 跳过 |

## 检查证据

两个原始 benchmark 根目录：

- `results/CrI3/directional-metric-benchmark-capacity-scan-20260930/capacity-scan/`
- `results/NiBr2/directional-metric-benchmark-capacity-scan-20260930/capacity-scan/`

在上述根目录内查找 `.h5`、`.hdf5`、`.npy`、`.npz`，每种文件计数均为零。
现存 `benchmark_manifest.json` 中每材料有四个结构、每结构 72 个 full 状态和一个
full-closure 状态；但 `jobs/<model>/` 原始输出目录整体不存在，manifest 指定的
`inputs/graph/<material>-directional-benchmark.infer-*.memory.npz` 也不存在。

历史 score 脚本与 `code/evaluation/directional_benchmark_score.py` 的预测定位规则
均使用该根目录的 `jobs/<model>/.../hamiltonian_pred.h5`，没有提供另一处原始数据路径。
检查 `control/server-files/index.json` 与模型映射记录，未找到这批 capacity-scan
预测的其他位置。索引对目录标注 `complete` 是索引记录字段，不代表原始预测完整。

`/home/lws/projects/xdeeph` 是指向当前项目的链接；相关 legacy evaluation
路径同样是当前 results 的别名。两个相关临时目录
`tmp/postprocess-benchmark/` 与 `tmp/postprocessing-benchmark-fez0o44o/` 无原始数组
容器，其中保留的 manifest 对应另一 benchmark 模型，不能替代本任务数据。
因此，本次检查未找到可用的同批原始预测副本；没有推断其丢失原因或执行任何清理。

NiBr2 另有覆盖差异：历史 `submission.json` 明确记载
`capacity-scan-gaussian-default128` 为 `unavailable`，原因为
`no valid checkpoint for NiBr2/capacity-scan-gaussian-default128`。
历史模型结果目录也只有五个。当前正式 retrain G128 不属于这批 20260930 数据，
本次未用其他实验结果补位。

## 本次产出与停止点

每材料的新目录 `results/<material>/spec-rough-v1-s1-reanalysis/` 包含：

- `status.json`：检查路径、文件计数、每模型历史状态及跳过原因；N、K 均为 null。
- `availability.csv`：六个期望 short 模型的可用性记录。
- `source-sha256.json`：旧 benchmark 文件的只读 SHA-256 快照，写入新目录后再次核对一致。

未生成 P 谱表、四分区 log 图、near-target 叠图、重新计算的闭合误差或曲线形状描述。
旧 `noise_robustness.csv` 仍保留；因缺少对应 0°/360° 矩阵，未将旧数值冒充本次
重算结果。响应范数 CSV 不包含矩阵元的复数相位与逐元素变化，不能据此重建所需频谱。

已按“原始预测不在就记录后停止”结束 S1，没有选择 K、解释平台来源、评判模型或启动后续任务。
