# 新存储入口

用本目录的版本。上一轮入口、pilot 和全部旧产物原样保留；不要再用上一轮默认保留 compact 的入口提交新实验。

默认 `--storage-mode stats-only`。成功后只留统计和完整回执（配置、运行日志收入回执），原始矩阵在节点本地生成，校验后删除本任务临时目录。不在 `/share` 回退推理；本地空间不足直接拒绝。失败保留本地原件和 `v2/failed/` 副本。

一次提交用 `submit.py`。它从入口及明确任务索引生成整批任务列表，写估算和选择清单，超过 20 GiB 拒绝；确实需要时加 `--confirm-over-20gib`。只有 `--submit` 才会调用 sbatch，先不加可查看记录。每次用新的 `--record` 文件名。

例子（选项放在位置参数之后）：

```bash
PY=/share/lws/environments/deeph/bin/python
V=/share/lws/projects/xdeeph/control/storage-slim-20261011/v2
$PY -B "$V/submit.py" wide --protocol se --material CrI3 --indices 0 1 --record example-stats.json
$PY -B "$V/submit.py" wide --protocol se --material CrI3 --indices 0 1 --record example-compact.json --storage-mode compact --storage-models CrI3-G96-short-seed42 --storage-structures 10_9
$PY -B "$V/submit.py" wide --protocol se --material CrI3 --indices 0 1 --record example-audit.json --storage-mode audit --storage-models CrI3-G96-short-seed42 --storage-structures 10_9
```

在上述命令末尾加 `--submit` 实际提交。compact 必须明确模型列表和结构列表，只保存两者交集；其它任务仍按 stats-only。audit 一次实验只允许一个模型、一个结构，保留该结构的全部扰动原始 HDF5；默认不留完整审计。禁止 all、全部及通配符。

checkpoint 用 `checkpoint-task --indices ...`（模型 ID 是 point 的 label 加 @epoch 和 epoch 数字，例如 CrI3-G128-long-seed43@epoch139）；mechanism 用 `mechanism --indices ...`（ID 是 models.json 的 id）；formal/basis/capacity/a3 用对应入口名和 `--config --manifest --model-id --material`；bs1 用 `bs1-remeasure --manifest --job-names ...`（模型 ID 是 model_key）。任务执行脚本的直接命令行适合单任务调试，正式提交必须经过整批 submit.py 的门槛。

估算使用 pilot 完整持久目录的文件字节数，包含回执、CSV、统计小归档；compact 和 audit 使用上一轮实测原件大小。失败副本不属于成功占用估算，不能保证故障情况下的空间上限。不同结构大小变化会影响估算。
