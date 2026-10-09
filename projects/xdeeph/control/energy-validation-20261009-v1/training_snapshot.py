import json,re,subprocess,statistics
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');p=json.loads((C/'second-batch-cachefixed-submission.json').read_text());reference=json.loads(Path('/share/lws/projects/xdeeph/control/fp64-x64in-followup-20261009/training-prepared/plan.json').read_text());ref={j['name']:j for j in reference['jobs']};zone=ZoneInfo('Asia/Shanghai');now=datetime.now(zone)
queue=subprocess.check_output(['squeue','-h','-j',','.join(j['job_id'] for j in p['jobs']),'-o','%i|%T|%M|%N'],text=True);states={r.split('|')[0]:r.split('|')[1:] for r in queue.splitlines()};rows=[]
for j in p['jobs']:
 d=Path(j['script']).parent;logs=list(d.glob('outputs/*/deepx.log'));assert len(logs)==1
 text=logs[0].read_text();matches=re.findall(r'\[\s*(\d{2}\.\d{2}-\d{2}:\d{2}:\d{2})\s*\]\s+\[train\]\s+Epoch\s+(\d+)\s+\|\s+Time\s+([\d.]+)',text)
 times=[datetime.strptime('2026-'+r[0],'%Y-%m.%d-%H:%M:%S').replace(tzinfo=zone) for r in matches];expected=ref[j['name']]['expected_final_epoch'];epoch=int(matches[-1][1]) if matches else 0
 intervals=[(b-a).total_seconds() for a,b in zip(times[:-1],times[1:])][-5:]
 if intervals:
  median=statistics.median(intervals);eta=(times[-1]+timedelta(seconds=(expected-epoch)*median)).isoformat();basis='Recent epoch timestamp spacing, including validation/checkpoint overhead'
 else:
  median=None;eta=j['estimated_finish_with_compile_allowance'];basis='Historical throughput plus 20% and 1h compilation allowance; first epoch not yet available'
 assert states[j['job_id']][0]=='RUNNING'
 rows.append({'name':j['name'],'job_id':j['job_id'],'state':states[j['job_id']][0],'node':states[j['job_id']][2],'epoch':epoch,'reference_final_epoch':expected,'recent_median_wall_seconds':median,'estimated_finish':eta,'estimate_basis':basis,'first_epoch_seconds':float(matches[0][2]) if matches else None,'log':str(logs[0]),'device':'gpu*1','dependency':None})
(C/'training-final-snapshot.json').write_text(json.dumps({'reported_at':now.isoformat(),'jobs':rows},indent=2)+'\n')
lines=['# 第二批训练最终提交状态','','截至 '+now.isoformat()+'，8 个训练均在运行，各占 gpu*1，无依赖，共享同材料×basis 的带文件锁 JAX 编译缓存；运行 split 已核对与保存 split 完全一致。','','| 配置 | Job | 状态 | Epoch | 首 epoch 秒 | 最近 epoch 总墙钟秒 | 预计完成（北京时间） |','|---|---:|---|---|---:|---:|---|']
for r in rows:lines.append(f"| {r['name']} | {r['job_id']} | {r['state']} | {r['epoch']}/{r['reference_final_epoch']} | {r['first_epoch_seconds'] if r['first_epoch_seconds'] is not None else '编译中'} | {r['recent_median_wall_seconds'] if r['recent_median_wall_seconds'] is not None else '尚无'} | {r['estimated_finish']} |")
lines+=['','已完成多个 epoch 的配置采用最近 5 个 epoch 时间戳间隔的中位数（含 validation/checkpoint 开销）估计；首个 epoch 尚未完成的配置使用历史吞吐加 20% 与 1 小时编译余量。Seed 变化和吞吐变化可能影响停止 epoch 与完成时间。','','CrI3 G128 short/long 首个 epoch 193.62/192.46 秒，第一批约 5,200 秒，证实缓存复用；其他尚处于首次编译的配置不能宣称已省去首 epoch 编译。NiBr2 共享缓存开始时为冷缓存。','','[完整提交与缓存修复记录](training-results.md)。初次失败的输出、日志和全部旧结果均保留；HANDOFF 未修改。']
(C/'training-final-snapshot.md').write_text('\n'.join(lines)+'\n');print(json.dumps(rows,indent=2))
