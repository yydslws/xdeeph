import json
from pathlib import Path
B=Path(__file__).resolve().parent
sizes=json.loads((B/'measured-sizes.json').read_text());estimate=json.loads((B/'persistent-estimate.json').read_text());space=json.loads((B/'space/summary.json').read_text());pilot=json.loads((B/'final-pilot-complete.json').read_text());gate=json.loads((B/'submission-validation.json').read_text());protect=json.loads((B/'preservation-check.json').read_text())
total=estimate['total_bytes'];table='\n'.join(f"| {name} | {sizes[name]['stats_only_bytes']:,} | 完全相同 | 已删除 |" for name in ['CrI3','NiBr2','checkpoint-point22']);est='\n'.join(f"| {r['material']} | {r['models']} × 20 | {r['persistent_bytes']:,} | {r['MiB']:.2f} |" for r in estimate['rows'])
s=f'''按这次实测，完整评估（NiBr2 36×20、CrI3 16×20）在 /share 约留 {total/2**20:.2f} MiB（{total/2**30:.3f} GiB），成功任务不再默认留矩阵。
三个 CPU pilot 与上一轮逐项相同，指定单结构 compact 复算也逐位相同。
那约 123 GiB 仍不能确定归因：可见回收站为空，可查进程没有删除未释放文件；全盘 df 比一级 du 多约 {space['df_minus_du_GiB']:.1f} GiB，需要管理员查 JuiceFS 和历史快照。

## 默认怎么存

请用 v2/ 入口。默认 `--storage-mode stats-only`，只留统计文件和回执；配置、运行环境、推理日志都收入回执。原始 HDF5、runtime-model、配置、缓存在节点本地 /tmp 生成，统计与 hash 校验后只删除本任务拥有的临时目录。不在 /share 回退推理；本地盘不够就拒绝。

compact 必须加 `--storage-mode compact --storage-models MODEL_ID ... --storage-structures SID ...`，只留模型列表与结构列表交集；其它任务仍只留统计。audit 必须加 `--storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID`，一次实验只准一个模型、一个结构，保留该结构全部原始扰动 HDF5。没有默认审计结构，也不再每模型各留一份。禁止 all、全部和通配符。

正式提交走 `submit.py`。生成整批任务清单时算持久字节，写提交记录；超过 20 GiB 拒绝，只有明确加 `--confirm-over-20gib` 才能通过。加 `--submit` 才会 sbatch。本次只提交 CPU 验证，未提交完整评估。具体各入口参数和例子见 README.md，改动前后见 diffs/。

提交门槛验证通过：stats-only/compact/audit 三种记录都正确生成；真实 12 个 CrI3 结构的 compact 估算为 {gate['overlimit_bytes']/2**30:.2f} GiB，未确认被拒绝，加确认才放行；这两次检查均未提交作业。checkpoint 模型 ID 用 label@epoch数字，避免不同 epoch 被混成同一模型。

## pilot 实测

下面是最终版成功任务目录的文件字节和，不含已有 checkpoint/输入、控制脚本和 Slurm 调度日志。目录只含统计与 receipt.json；全部原始 HDF5 在删除前算 SHA256 和大小。节点本地盘为 qdd10nb24a10g1 的 /dev/sda2、ext4，/share 为 JuiceFS。

| pilot | /share 持久字节 | 与上一轮 | 临时目录 |
| --- | ---: | --- | --- |
{table}

最终版共 {pilot['comparisons']} 个 CSV 字段逐项相同，summary/completion JSON 也相同。比较见 final-pilot-comparison.csv、final-pilot-*.json。checkpoint DTR 只验证到旧 CSV 保存的 .9e 精度，不能声称恢复了旧 CSV 未保存的小数。

第一轮同样完成三个 stats-only CPU 重跑：CrI3 164,801 B、NiBr2 250,952 B、checkpoint 195,025 B，共 2,012 个字段相同；当时配置和日志单独保留。第一轮全部产物保留，见 pilot/、pilot-complete.json。最终版把这些记录收入回执，重新实跑确认，没有删除第一轮文件。

compact CPU 重跑只选 CrI3-G96-short-seed42 / 10_9，只生成 10_9.npz，大小 {sizes['CrI3']['compact_bytes']:,} B，没有 audit-raw；从 NPZ 复算 160 项 residual/residual_norm/response_norm/zero_noise/SNR 与上一轮逐位相同，见 pilot-compact-recomputed.csv/json。未选中模型/结构的 compact 是空操作，见 policy-validation.json。

故意把统计 CSV 写成 nan，finish() 拒绝清理，回执标 failed；原始 HDF5 的本地原件与 v2/failed/ 持久副本都保留，hash 相同。见 lifecycle-validation.json；合成 audit 验证还检查了指定结构的全部扰动输出都保存，另一结构没有写。失败产物的空间不计入成功任务估算。

## 完整规模的新估算

| 材料 | 规模 | 持久字节 | MiB |
| --- | --- | ---: | ---: |
{est}
| 合计 | 1,040 个结构任务 | {total:,} | {total/2**20:.2f} |

这替代上一轮整份计划“compact 加每模型审计约 2.214 TiB”的假设。现在默认只有约 {total/2**30:.3f} GiB。这里仍是整个 52 模型/检查点位置计划的成功结果总量，包含既有评估位置，不是未来净新增量。

按两个 wide pilot 的完整统计+回执文件字节外推。输入图和 checkpoint 已存在的占用不重复算；临时模型、原始推理和新缓存不在 /share 持久保留。回执大小会随模型路径、结构和日志改变，这不是精确配额保证。compact/audit 按上一轮实测每结构大小叠加；失败保留可能很大。见 measured-sizes.json、persistent-estimate.csv/json。

## 123 GiB 的只读排查

/share/.trash 的 ls -la 成功，一级和总 du 都为 0 B。juicefs 命令可用，但 status 要 META-URL，挂载点 /share 不能代替它；挂载参数未显示 trash-days，/share/.config 无权读取。保留天数无法确认。原始记录见 space/trash-*、juicefs-*、mount.txt。

当前主机可读 11 个进程、834 个进程无权查看；pilot 节点可读 15 个、1,391 个无权查看。可见进程均未找到 deleted 且指向 /share 的文件。不能覆盖其它用户或所有计算节点，因此不能说全集群为零。见 space/open-deleted*.json。

/share 一级 du 是可读取范围的小计（有权限不足，见 share-du-errors.txt），合计 {space['du_total_bytes']:,} B（{space['du_total_bytes']/2**30:.2f} GiB）；其中 /share/lws 1,323,376,142,848 B（1,232.49 GiB），其外目录合计约 12,248.05 GiB。最大的 /share/DeepH-pack 约 11 TiB。结束 df 已用 {space['df_used_bytes']:,} B，与本次 du 差 {space['df_minus_du_bytes']:,} B（{space['df_minus_du_GiB']:.2f} GiB）。du 漏掉了无权读取的目录，加上计量口径不同和并发写入，不能把整个差额直接算成删除未释放。权限不足包括 DeepH-pack/Outputs/tmp 的两个目录、ham-force/B2_MoS2_aims、大量 opencode-tmp 子目录及 uv-python 的一个 Python 目录。

历史 123 GiB 确定归因仍为 0 GiB。管理员需要查：卷配置 TrashDays、juicefs status --more 和各 session 的 sustained inode、全部挂载客户端的 open-deleted、元数据/后端对象回收队列、昨日和今日按用户/目录/时间的用量快照。当前目录尺寸无法反推昨天净增量。见 space/summary.json、interpretation.txt 和 share-du.txt。

## 数据保护与范围

HANDOFF 未更新，DeepH 未改，原脚本和旧计划未覆盖，没有删除任何已有文件。开始 squeue/scontrol 只读确认旧作业不引用 storage-slim；原活动/排队作业不暂停、不取消、不修改。新增代码和记录都在 v2/。只清理了本任务新生成、统计成功的节点临时目录；失败目录全部保留。旧 compact/audit/failed/scratch 原样保留，可清理文件只列在 cleanup-candidates-only.csv，不执行删除。

preservation-check.json 的开始/结束 SHA256 全部相同：{protect['all_unchanged']}，覆盖 HANDOFF、pilot checkpoint、输入图/manifest、上一轮 pilot 结果。所有 Python 语法和 sbatch shell 检查通过。数值重推理只覆盖请求的两个 wide 和 CrI3 checkpoint point；Ni checkpoint、mechanism、formal 和 bs1 分支只做适配检查，未宣称完整重推理验证。

结束 df -h /share 见 df-end.txt。Slurm accounting 数据库不可连接，无法取得 sacct；squeue、回执和完成记录保存了实际执行证据。
'''
(B/'results.md').write_text(s)
print(s.split('\n\n')[0])
