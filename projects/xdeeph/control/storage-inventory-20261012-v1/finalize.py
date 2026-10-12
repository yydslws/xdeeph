import json,csv,datetime,subprocess,hashlib
from pathlib import Path
from collections import defaultdict,Counter
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
J=lambda n:json.loads((B/n).read_text());rows=list(csv.DictReader((B/'candidates.csv').open()));links=list(csv.DictReader((B/'hardlinks.csv').open()));times=J('bs1-runtime-estimate.json');reg=J('regeneration-checks.json');corrected=J('summary.json').get('hardlink_nonfree_bytes_removed',0)
for r in rows:
 for key in ['大小_字节','文件数','可腾空间_字节','保留审计_字节']:r[key]=int(r[key])
 if r['类别'].startswith('f'):
  r['建议']='不能删';r['理由']+='；配置、训练日志、源码和其它未核明文件按保护规则保留'
 if r['类别'].startswith('c') and r['建议']=='可删' and '已从可腾量扣除' not in r['理由']:
  shared=sum(int(x['bytes']) for x in links if x['category'].startswith('c') and x['path'].startswith(r['路径']+'/'))
  if shared:
   r['可腾空间_字节']=max(0,r['可腾空间_字节']-shared);r['可腾空间_GiB']=round(r['可腾空间_字节']/2**30,6);r['理由']+=f'；其中{shared/2**30:.6f} GiB是硬链接，原件保留时不释放空间，已从可腾量扣除';corrected+=shared
 if 'bs1-test-remeasure' in r['所属实验']:
  old='/run-20261011' not in r['所属实验'];rr=[x for x in times if ('/run-20261011/' not in x['path'])==old];h=sum(x['seconds'] for x in rr)/3600
  if r['类别'].startswith('a'):r['重新生成耗时估算']=f'8个成功组GPU infer进度条时间串行合计约{h:.2f}小时（每组含infer等待/编译）；CPU重跑无计时，不能可靠估计；13历史模型不可恢复'
  if r['类别'].startswith('b') and '此图含多个训练配置profile' not in r['理由']:r['理由']+='；此图含多个训练配置profile，生成时需保留各模型原始split和prepare脚本，不能改用同名模型'
# Record elapsed inference evidence for bs1 in regeneration sidecar.
for root,v in reg.items():
 if 'bs1-test-remeasure' in root:
  rr=[x for x in times if ('/run-20261011/' in x['path'])==('/run-20261011' in root)];v['time']=f'8个成功组GPU infer日志合计{sum(x["seconds"] for x in rr)/3600:.2f}小时；CPU未知';v['timing_evidence']=rr
(B/'regeneration-checks.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2))
with (B/'candidates.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=J('summary.json');s.update(direct_free_bytes=sum(r['可腾空间_字节'] for r in rows if r['建议']=='可删'),audit_free_bytes=sum(r['可腾空间_字节'] for r in rows if r['建议']=='保留一个审计样本后可删'),hardlink_nonfree_bytes_removed=corrected)
s['uncertain_bytes']=sum(r['大小_字节'] for r in rows if r['建议']=='不确定');s['protected_bytes']=sum(r['大小_字节'] for r in rows if r['建议']=='不能删')
s['total_releasable_bytes']=s['direct_free_bytes']+s['audit_free_bytes'];s['recommendation_counts']=dict(Counter(r['建议'] for r in rows));s['free_by_category']={k:sum(r['可腾空间_字节'] for r in rows if r['类别'].startswith(k)) for k in 'abcdef'}
(B/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat();df=subprocess.check_output(['df','-B1','/share'],text=True);dh=subprocess.check_output(['df','-h','/share'],text=True);(B/'df-end-bytes.txt').write_text(df);(B/'df-end.txt').write_text(dh);freebytes=int(df.splitlines()[1].split()[3]);gi=lambda x:f'{int(x)/2**30:.2f}'
best=sorted([r for r in rows if r['可腾空间_字节']>0],key=lambda r:-r['可腾空间_字节']);unc=sorted([r for r in rows if r['建议']=='不确定'],key=lambda r:-r['大小_字节']);protected=sorted([r for r in rows if r['建议']=='不能删' and r['是否被作业依赖'].startswith('是')],key=lambda r:-r['大小_字节'])
# A concise table uses directory/category pairs; precise payload files remain in the inventory manifest.
lines=[f'本轮确认可作为清理候选的空间约 **{gi(s["total_releasable_bytes"])} GiB**：直接可删 **{gi(s["direct_free_bytes"])} GiB**，保留完整审计结构后可删 **{gi(s["audit_free_bytes"])} GiB**；这是建议量，本轮实际删除为0。最稳妥的大项是NiBr2稳健交换和多曲线的非审计Hamiltonian输出，以及fp64机制实验的可重建输入图；分析行数已核对，当前未发现作业依赖，模型和生成来源还在。最大的v3老评测、其它未对上完整计划的实验，以及来源不明/有硬链接的副本，需要用户判断，本轮不计入可腾空间。','',f'盘点日期：2026-10-12；结束检查时间（北京时间）：{now}。','',f'扫描了 results/、experiments/、control/、tmp/ 下 **{s["experiment_directories"]} 个实验/评测分组、{s["files"]:,} 个文件**，清单 **{len(rows)} 行**；至少1 GiB的所有分组均在 directory-sizes.csv 和 category-summary.csv 中。checkpoints/、runs/只用于核对原件。文件数/大小按现存普通文件统计，符号链接不重复追踪，不含目录自身的4KiB；硬链接不释放的部分已从建议量扣除，目录占用表本身是路径占用口径。','', '## 按可腾空间排序（前15项）','', '| 路径（相对项目） | 类别 | 可腾GiB | 保留审计GiB | 建议/理由 |','|---|---|---:|---:|---|']
shortreasons={'a':'计划/成功子集与分析行数相符；保留每模型一个源结构的全部扰动','b':'源图、模型和脚本仍在，可CPU重建；重建源不在候选中','c':'参数/状态逐文件SHA256与保留原件一致，配置和日志保留','d':'独立编译/Python缓存，无当前依赖'}
for r in best[:15]:lines.append(f'| `{str(Path(r["路径"]).relative_to(R))}` | {r["类别"]} | {gi(r["可腾空间_字节"])} | {gi(r["保留审计_字节"])} | {r["建议"]}；{shortreasons.get(r["类别"][0],"")} |')
lines+=['','## 哪些必须保留','', '- 所有checkpoint原件、原始训练状态、训练配置、训练日志、dataset split、结果CSV/JSON/汇总/图、科研原始数据和文档均保留。CSV中的“c 可删”仅指经全量SHA256确认的重复params/states payload，绝不包括模型原件或配置。','- 候选不是整目录删除指令。a/b/d只针对 files.tsv.gz 中对应类别的文件；e/f、审计结构和依赖文件均保留。','- 本轮确认198个模型目录的params/states逐文件SHA256一致；它们不一定全部可删，当前作业依赖和重建源模型已排除。详见 model-copy-verification.json 和 model-sha256.csv。',f'- 模型硬链接中约 **{gi(corrected)} GiB** 即使删副本路径也不释放空间，已经从总可腾空间扣除。','', '## 审计样本怎么算','', '- 多曲线：每个NiBr2模型保留结构265的三个Ni大圆，219个Hamiltonian文件；CrI3补充seed每模型保留一个结构的21个状态。共保留约72.15 GiB。','- fp64机制：scaling每模型保留一个结构在全部5个尺度下的105个状态；crossing只有结构256，1616个输出全部保留。a类共保留约39.98 GiB。','- 稳健交换：每模型保留一个完整结构的原始输出；bs1重测保留每模型一个test结构在原训练bs/bs1两种协议下的输出，校验模型也保留样本。','- audit-samples.json 给出所有保留文件路径。未核实审计完整的行不计入可腾空间。','', '## 当前作业依赖','', '- **19000/19002/19004–19014**：NiBr2两倍长训练与后续16 checkpoint评测。保留 experiments/nibr2-double-long-20261011-v1/ 全部；训练图与训练配置、checkpoints/或control/中源模型；results/summaries/basis-seeds-followup-20261010-v1/NiBr2/tasks.json 和其图/manifest；control/storage-slim-20261011/v2/ 代码；control/energy-validation-20261009-v1/runtime-deps/；tmp/smoke-g128-xlafix-20261005/runtime/；推理Python环境。','- **19449**：等19002的evaluation-models.json，读取两倍长训练保存的16个epoch、results/summaries/basis-seeds-followup-20261010-v1/mechanism/ 的参照数组、j-error-v2的bootstrap索引/分层定义/worker与metrics；这些目录和源checkpoint保留。','- **19612/19613/19602**：CrI3 5/10/20度CPU重测、bridge和最后汇总。保留36个selected best checkpoint、wide-pilot/inputs/下的manifest和图、它们指向的原始训练图、se-taylor-wide-v1/new-jax-cache/、旧wide统计/回执、basis-seeds-followup/CrI3/comparison/及provenance、源脚本和运行环境；结束报告还会重新读取preservation-check中列出的文件做哈希。','- 19595 已取消/部分子任务完成；19601 已不在当前队列且scontrol查不到，不能把它们旧编号当当前运行状态。新的实际入口为19612/19613；19602仍排队。结束快照没有新增作业编号。','- dependencies.csv列出具体路径及来源脚本/参数；scontrol-jobs.json、active-scripts.json、job-19602.sh保存检查证据。静态目录引用采用保守保留，不声称每个文件都被前向读取；未来用户执行清理前必须重查队列。','', '## 不确定项（不计入总可腾空间）','', '| 路径（相对项目） | 类别 | GiB | 原因 |','|---|---|---:|---|']
for r in unc[:12]:lines.append(f'| `{str(Path(r["路径"]).relative_to(R))}` | {r["类别"]} | {gi(r["大小_字节"])} | {r["理由"][:220].replace("|","/")} |')
lines+=['','- **v3-gated-evaluation**：约308.10 GiB，其中输入图277.52 GiB、原始输出27.81 GiB；42行summary含failed/pending/running/unavailable，结果不完整，且有7个原checkpoint缺失。只能将具体完成模型另作进一步核验，不能整目录删。','- **CrI3 wide-pilot/jobs**：本次扫描没有原始hamiltonian_pred.h5可腾；约34.26 GiB输入图仍被新重测和最终保护核验依赖。以前的目录名/大小不能代替当前逐文件统计。','- **bs1两轮**：只确认3个可直接运行目标+2个校验的8个成功推理组和1472行逐结构结果；13个历史模型因架构不兼容未获MAE，失败模型副本/配置仍保留。','- 对没有完整计划或耗时回执的实验，明确写“不确定”，不靠文件扩展名猜测可删，也不把不存在的CPU估时凑成数字。','', '## 删后重新生成要多久','', '| 实验 | 原推理耗时证据 | 输入图生成 | 保留来源/脚本 |','|---|---|---|---|']
for root,v in reg.items():
 if root in [str(R/'results/summaries/checkpoint-learning-20261010-v1')]:continue
 lines.append(f'| `{str(Path(root).relative_to(R))}` | {v["time"]} | {v["graph_time"]} | `{v["script"]}`；精确源模型、图、回执见regeneration-checks.json |')
lines+=['','这些数值是各任务运行时间相加，不等于并行墙钟；CPU任务每任务4线程，因此CPU核小时大约再乘4。GPU任务只报告原GPU耗时，CPU复现无同协议计时就写未知；重编译、复制、I/O和完整能谱分析会另加时间。输入图准备未单独计时，不把文件mtime差冒充运行耗时。','', '## 分析和引用证据','', 'analysis-checks.json逐项保存计划数与CSV行数核验；evidence-csv.json保留所有扫描到的CSV行数/状态，references.json保存本实验报告和后续引用。最终completed-results优先于旧current-results快照。','']
checks=J('analysis-checks.json')
for p,x in checks.items():lines.append(f'- `{str(Path(p).relative_to(R))}`：'+('完整' if x['complete'] else '不完整/不确定')+'。'+x['note']+'；报告：`'+x['report']+'`。')
lines+=['', '## 空间和执行记录','',f'- /share 结束剩余 **{freebytes/2**30:.2f} GiB**，使用率98%；输出见df-end.txt。共享盘会随其他任务变化。',f'- 本轮只读CPU盘点/hash，以nice 19、ionice idle运行；没有调用推理、训练或sbatch，没有改动/停止任何作业，没有删除或移动文件。所有新增文件仅在本目录，HANDOFF未更新。', '- 清单是本次盘点快照。扫描期间其它作业仍正常写入，因此活动目录大小可能继续增长；推荐可删项均排除了当前依赖。', '- 原始盘点：files.tsv.gz；分组大小：directory-sizes.csv；六类组成：category-summary.csv；审阅入口：candidates.csv。']
(B/'results.md').write_text('\n'.join(lines)+'\n')
# Compact exact scope/coverage checks.
coverage=list(csv.DictReader((B/'directory-sizes.csv').open()));large=[x for x in coverage if int(x['allocated_bytes'])>=2**30];missing=[x['path'] for x in large if not any(r['所属实验']==x['path'] or r['所属实验'].startswith(x['path']+'/') for r in rows)];errors=J('scan-errors.json')
validate=dict(scan_errors=errors,large_groups=len(large),missing_large_groups=missing,sum_rows_bytes=sum(r['大小_字节'] for r in rows),scan_bytes=s['total_scanned_allocated_bytes'],nonoverlap_rows_match=sum(r['大小_字节'] for r in rows)==s['total_scanned_allocated_bytes'],candidate_dependent_free_rows=[r['路径'] for r in rows if r['可腾空间_字节'] and r['是否被作业依赖'].startswith('是')],HANDOFF_sha256=hashlib.sha256((R/'HANDOFF.md').read_bytes()).hexdigest())
(B/'validation.json').write_text(json.dumps(validate,ensure_ascii=False,indent=2));assert not missing and not errors and validate['nonoverlap_rows_match'] and not validate['candidate_dependent_free_rows'],validate
print('TOTAL GiB',gi(s['total_releasable_bytes']),'DIRECT',gi(s['direct_free_bytes']),'AUDIT',gi(s['audit_free_bytes']),'hardlink deduction',gi(corrected),'large groups',len(large),flush=True)
