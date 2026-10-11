import json,subprocess
from pathlib import Path
C=Path(__file__).resolve().parent;s=json.loads((C/'execution-summary.json').read_text());p=json.loads((C/'preservation.json').read_text());assert s['done'] and p['all_retained_files_unchanged']
def df(path):
 row=Path(path).read_text().splitlines()[1].split();return dict(used=int(row[2]),available=int(row[3]))
before=df(C/'df-start-bytes.txt');after=df(C/'df-end-bytes.txt');delta=after['available']-before['available']
(C/'space-change.json').write_text(json.dumps(dict(start=before,end=after,available_increase_bytes=delta,available_increase_GiB=delta/2**30,deleted_file_GiB=s['deleted_GiB'],note='shared volume is concurrently used; df delta is not an exclusive attribution to this deletion'),indent=2)+'\n')
(C/'squeue-end.txt').write_text(subprocess.check_output(['squeue','-h','-o','%i %j %T %Z %o'],text=True))
text=f'''已按用户本次明确授权删除最早那批 CrI3 wide 的原始推理输出：11,700 个文件，合计 {s['deleted_GiB']:.3f} GiB（{s['deleted_bytes']:,} 字节）。

范围仅为 `/share/lws/projects/xdeeph/results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs/seed42|43|44/*/outputs/**/hamiltonian_pred.h5`。3 个 seed 各 20 个结构，每结构 195 个状态；每个 seed 删除 3,900 个文件、75.804 GiB。没有递归删目录，空目录保留。

60 个任务的完成回执、每任务 32 条方向统计、1,920 条汇总及各 seed 几何/算术 DTR 均已核验完整、非空且有限。原始 HDF5 状态与 manifest 逐项对应。用户明确删这整批原始输出，因此不额外生成 compact 或完整审计副本。

检查了运行/排队脚本的读入路径：它们复用原 pilot 的输入图、manifest 和统计 CSV，并在自己的本地 scratch 推理；不读取被删的旧 raw。模型、checkpoint、输入图、manifest、CSV/JSON、配置、日志、共享缓存均保留。{len(p['before'])} 个保留文件开始/结束 SHA256 相同；20 个输入图的大小、inode、mtime 相同。HANDOFF 没改；作业未暂停、取消或修改。

删除前完整清单为 deletion-manifest.csv，并已在第一次 unlink 前追加到 `control/cleanup/a-class-deletion-20261010.csv`。逐模型执行和空间日志为 execution.jsonl，执行总表为 execution-summary.json，依赖核查为 dependency-review.json。记录永久保留。

结束 `/share` 可用约 {after['available']/2**30:.2f} GiB；相比开始增加 {delta/2**30:.2f} GiB。共享盘还有并发写入，df 差值不等于本次删除的独占净增量。df 原始输出见 df-start.txt、df-end.txt。
'''
(C/'results.md').write_text(text)
base=C.parent/'results.md'
with base.open('a') as f:f.write('\n## 后续明确授权清理\n\n2026-10-11 用户另行明确授权删除最早 CrI3 wide 的 227 GiB 原始推理输出。已删除 11,700 份 HDF5，共 227.411 GiB；统计、输入、模型与日志保留。详情见 cleanup-early-cri-wide/results.md。这次授权只针对该旧批次，不扩大到其它 pilot/audit/failed/scratch。\n')
print(text)
