from pathlib import Path
import json,hashlib
R=Path('/share/lws/projects/xdeeph');C=R/'control/status-20261017'
start=json.loads((C/'preservation-start.json').read_text());end={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in start};bad=[p for p in start if start[p]!=end[p]]
(C/'preservation-end.json').write_text(json.dumps(end,indent=2)+'\n');(C/'preservation-check.json').write_text(json.dumps({'checked_files':len(start),'all_equal':not bad,'mismatches':bad,'scope':'Old experiment documents/results and submission/completion receipts. No checkpoint/graph/split opened. Initial source inspection preceded baseline; protects subsequent writing/registration phase.'},indent=2)+'\n');assert not bad
assert (R/'HANDOFF.md').read_text().endswith((C/'HANDOFF-before-20261017.md').read_text())
sources=json.loads((C/'registered-sources.json').read_text())['source_files'];assert all(hashlib.sha256((R/x['path']).read_bytes()).hexdigest()==x['sha256'] for x in sources)
(C/'report.md').write_text('''# 2026-10-17 状态与DTR收口

状态、DTR综述和HANDOFF已更新；本任务未提交、取消或修改计算作业，也未执行新物理评估。

最后核对：2026-10-17 01:37:15（Asia/Shanghai）。最初队列为空，最后并行主线已启动pilot：

| Job | 状态 | 实验 | 节点 / 已运行 |
|---|---|---|---|
| 24906 | RUNNING | onsite-shift-correction-20261017-v1，主代理提交 | qdd10nb24a04g1 / 1:24 |

无PENDING作业。partition名为gpu不代表申请GPU；请求资源见主线记录。sacct可用但数据库不可连接，无法补证历史终态/退出码，不把队列消失当完成。原始输出：`squeue.txt`、`sacct.txt`、`slurm-status.json`。

加权训练完成661 epoch，best J13/DFT=0.773766 [0.746197,0.804575]，整体MAE/原long=0.982391，未过J≥0.9门槛。旧文字缺少的“两倍长”是独立未加权 `nibr2-double-long-20261011-v1`：已有1322 epoch、15 checkpoint完成汇总，末周期1246 J=0.633887、MAE=2.91645e-5、DTR=0.000261131，仍停原long附近。直接复用已有链产物，未重算；补遗见 `weighted-double-long-status.md`，不改旧实验文件。

交付：

- `results/summaries/dtr-conclusion-20261017/conclusion.md`：7项证据附数字和路径，DTR作为次要质量指标，不作为物理精度替代；约5%不是严格上界，最高5.522%。
- `HANDOFF.md`：新增10-17状态及10-10至10-16全部34个实验的一句话结论/来源，10-06原文完整保留为历史。
- `control/jobs/experiment-index-20261017.md`：200个experiment/job登记和最新队列；派生JSON在 `control/evaluations/experiment-receipts-20261017/`，保留原receipt及JSON pointer；主线24906已登记。
- `control/jobs/current.md`、`control/jobs/README.md`：完整索引入口及自动刷新局限说明。

跟踪器既有500行硬截断，本轮发现2200行，自动表不能覆盖所有后续实验。遵照仅文档要求未改代码；登记源可被发现器读取，但下次刷新仍会截断且重建current.md手动附加段。完整索引与README入口保留，不宣称永久修复自动刷新。

保护：135个旧文件在文档编写阶段起止SHA256完全一致，76份submission源另逐项复核一致；未打开checkpoint、图或split，无删除。首次只读浏览先于hash基线，故核验不覆盖该最初浏览时间段。见 `preservation-check.json`、`preservation-start.json`、`preservation-end.json`。HANDOFF历史原文已程序验证逐字保留。
''')
(C/'completion.json').write_text(json.dumps({'done':True,'jobs_submitted_by_this_task':0,'old_files_sha256_equal':True,'old_files_checked':len(start),'source_receipts_checked':len(sources),'registered_records':200,'dated_experiments_in_handoff':34,'automatic_snapshot_limitation':'Existing 500-row truncation unchanged; persistent full index provided.','hash_baseline_limitation':'First read-only inspection preceded baseline.'},indent=2)+'\n')
print('verified',len(start),'old files,',len(sources),'source receipts, intact HANDOFF history')
