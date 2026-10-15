"""Statistics-only completion audit; never reads/writes raw arrays; prior statistics are read-only."""
import json,csv,hashlib,subprocess,shutil,statistics
from pathlib import Path
E=Path(__file__).resolve().parent.parent;C=E/'control'
rows=list(csv.DictReader((E/'layer-diff.csv').open()))
# Replace any shortened representation with the full public attributes recorded on preview modules.
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 files=list(C.glob('refined-'+mid+'-*-model-inventory.json'))
 if not files:continue
 inventory=json.loads(files[0].read_text());lookup={(r['path'],r['class_name']):r for r in inventory}
 for row in rows:
  if row['model']==mid and (row['path'],row['class_name']) in lookup:row['attributes']=json.dumps(lookup[(row['path'],row['class_name'])]['attributes'],ensure_ascii=False)
with (E/'layer-diff.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
checks=list(csv.DictReader((E/'fix-check.csv').open()));assert len(checks)==48
report=(C/'refined-report.md').read_text();report+='\n## 严格逐层阈值与填充起点补充\n\n'
report+='若仅按模块进入次序排序，根模块order=0必然最早进入、却最后才返回；这里用输出产生次序定位因果传播起点，并同时保留原进入序号。每模型584次调用，共1168行；主相对差列是各输出叶的最大相对Frobenius差，combined_relative_difference是所有物理输出叶合并的相对Frobenius差。整数输出只记录形状、不参与浮点误差。填充输出的行数、范数和平均特征相对差记录于padding_details。\n\n'
report+='|模型|统计|首个输出越阈调用|模块|相对差|\n|---|---|---:|---|---:|\n'
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 rr=sorted([r for r in rows if r['model']==mid],key=lambda r:int(r['return_order']))
 for key,label in [('relative_difference','逐叶最大'),('combined_relative_difference','合并全部输出')]:
  row=next(r for r in rr if r[key] and float(r[key])>1e-12);report+=f"|{mid}|{label}|{row['order']}|{row['path']}|{float(row[key]):.8g}|\n"
 report+='\n'
report+='层表直接比较模块原始输出，最终fix-check则按正式后处理读取物理Hamiltonian块；二者口径不同，根模块原始相对差不直接替代最终H指标。\n\n'
report+='填充节点的第一处明显差异更早：SO3NodeEmbedding，调用5。调用6返回逐边特征，调用5按边起点scatter-sum后乘0.02返回逐节点特征；在两个模型与两个胞、6个SO3输出叶上，最佳系数均为0.02，最大拟合相对残差见control/embedding-sum-formula.json（<4e-16），按边终点聚合的候选明显不符。虚拟起点只有一个，但相连填充边数随胞翻倍，因而其聚合特征翻倍。这是按节点的局部求和，不是另一处全batch归一化；随后填充信息通过已有TRLayerNorm的全batch分母污染真实边。物理输出早期1e-12量级差异按实测保留，不把这些差异断言为另一种大小公式。\n\n'
form=json.loads((C/'norm-formula.json').read_text());report+=f"TRLayerNorm原始全batch平方和公式的24项扇区检查最大相对残差为{max(r['formula_relative'] for r in form):.8g}。\n"
report+='\n### 原有校正下 E 扇区的实测分母分项\n\n|模型|胞|层|真实平方和|填充平方和|填充占总平方和|\n|---|---|---:|---:|---:|---:|\n'
for r in form:
 if r['sector']=='E':
  layer=r['path'].split('/nn_joint_blocks/')[1].split('/')[0];frac=r['Qpadding']/(r['Qreal']+r['Qpadding']);report+=f"|{r['model']}|{r['cell']}|{layer}|{r['Qreal']:.9g}|{r['Qpadding']:.9g}|{frac:.9g}|\n"
report+='\n这些是已有sqrt(c)校正下的捕获，后层真实平方和已经受前层差异影响，不能把后层数值直接当作独立尺度定律。补充校正只使用逐扇区实测公式与3×3参考填充贡献。O扇区填充贡献在全部捕获中为0。\n'
probe=json.loads((C/'embedding-fix-probe.json').read_text());probe_pad=json.loads((C/'embedding-fix-probe-padding.json').read_text())
report+=f"\n另做一次同作业内的否定对照：只把SO3NodeEmbedding的虚拟节点聚合输出除以真实节点倍数，保留sqrt(c)的TRLayerNorm校正。G160-long/103/6×3此处虚拟输出相对3×3最大差{max(r['corrected_dummy_relative'] for r in probe_pad):.6g}，但最终H相对差仍为{probe['relative']:.8g}，hopping MAE为{probe['hopping_MAE_u_eV']:.8g}μeV。因此仅修正这一最早的虚拟节点聚合不足以修复全网络；本报告没有把它当作最终修复，也不猜测其后所有填充传播算子的内部公式。该对照只保存统计，详见control/embedding-fix-probe*.json。\n"
# Padding manifest is explanatory, not a dump of full arrays.
pad=json.loads((E/'padding-rows.json').read_text());pad['_explanation']={
 'node_padding':{'count':2,'species_id':250,'magmom':[0,0,0,0],'global_batch':-1,'role':'dummy source and target for alignment/padding edges; physical graph has no atoms of species 250'},
 'edge_layout':{'3x3':{'real_nodes':27,'batch_nodes':29,'physical_edges_with_onsite':1053,'batch_edges':1082,'real_non_onsite':1026,'padding_in_TRLayerNorm':27,'tail_self_loops':29},'6x3':{'real_nodes':54,'batch_nodes':56,'physical_edges_with_onsite':2106,'batch_edges':2162,'real_non_onsite':2052,'padding_in_TRLayerNorm':54,'tail_self_loops':56},'6x6':{'real_nodes':108,'batch_nodes':110,'physical_edges_with_onsite':4212,'batch_edges':4322,'real_non_onsite':4104,'padding_in_TRLayerNorm':108,'tail_self_loops':110}},
 'edge_sort_index':'sorted position -> original/extended input position; edge_index and edge_key already sorted, global_edges_batch indexed by edge_sort_index to obtain sorted structure labels',
 'padding_edges':'remaining non-onsite rows connect dummy source (Nreal) to dummy target (Nreal+1), identical zero-distance features. Tail contains one self-loop per physical/dummy node; physical onsite edges are graph data, dummy self-loops are padding.',
 'participation':'dummy-node local scatter-sum has no direct physical connection; TRLayerNorm includes nonzero E padding features in its sum over all rows, allowing indirect global influence. O padding sum was zero in all captured cases.',
 'c_real':'count only sorted non-onsite rows with global_edges_batch>=0, divided by reference real non-onsite count 1026',
 '6x6_evidence':'user-provided dimensions and this task validation input geometry/record shapes; per-inference receipts and module captures for fix runs confirm node/edge counts',
}
(E/'padding-rows.json').write_text(json.dumps(pad,indent=2,ensure_ascii=False)+'\n')
# Validate the fixed calibration actually used separate formal-model predictions.
old=[]
with (E/'fix-check.csv').open() as f:old=list(csv.DictReader(f))
assert sum(r['c1_passed']=='True' for r in old)==16

prior=list(csv.DictReader((E.parent/'supercell-size-test-20261015-v1/A-B-supercell.csv').open()));baseline_audit=[]
for r in old:
 if r['cell']!='3x3':continue
 a=next(x for x in prior if x['model']==r['model'] and x['structure_id']==r['structure_id'] and x['supercell']=='3x3' and x['corrected']=='False');delta=float(r['hopping_MAE_u_eV'])-float(a['hopping_MAE_u_eV']);assert abs(delta)<1e-7
 baseline_audit.append(dict(model=r['model'],structure_id=r['structure_id'],old_hopping=float(a['hopping_MAE_u_eV']),new_hopping=float(r['hopping_MAE_u_eV']),absolute_difference=delta))
(C/'formal-vs-old-statistics.json').write_text(json.dumps(baseline_audit,indent=2)+'\n')
report+='\n16项3×3基准还与上个实验只读CSV交叉核对，hopping MAE均复现，详情见control/formal-vs-old-statistics.json。\n'

report=report.replace('Qpad_3x3 是同一模型在结构103、3×3正式路径的实测填充贡献','Qpad_3x3 是同一模型、同一待验证结构在3×3正式路径的实测填充贡献').replace('3×3参考填充统计按模型保存','3×3参考填充统计按模型和结构保存')
report+='\n首轮只用结构103参考时，B16-long/112的两个超胞为1.89e-10，未达目标，因此保留fix-check-initial.csv作为否定结果。最终全48项重新运行，均使用同模型同结构3×3的实测填充参考；最终表为fix-check.csv。这是依赖参考统计的诊断校正，尚不是无需参考前向的通用补丁。\n'
maxrel=max(float(r['relative_difference']) for r in old);maxc1=max(float(r['c1_formal_relative_difference']) for r in old if r['c1_formal_relative_difference'])
summary=f"\n四模型×四结构全部完成：16个c=1对照最大相对差{maxc1:.3g}；32个超胞对照最大相对差{maxrel:.3g}，目标≤1e-10。\n\n|模型|6×3最大相对差|6×6最大相对差|3×3 hopping平均μeV|6×3 hopping平均μeV|6×6 hopping平均μeV|\n|---|---:|---:|---:|---:|---:|\n"
for mid in dict.fromkeys(r['model'] for r in old):
 a=[r for r in old if r['model']==mid];m6=max(float(r['relative_difference']) for r in a if r['cell']=='6x3');m66=max(float(r['relative_difference']) for r in a if r['cell']=='6x6');means=[sum(float(r['hopping_MAE_u_eV']) for r in a if r['cell']==cell)/4 for cell in ['3x3','6x3','6x6']];summary+=f"|{mid}|{m6:.6g}|{m66:.6g}|{means[0]:.9g}|{means[1]:.9g}|{means[2]:.9g}|\n"
report=report.replace('## 补充校正结果',summary+'\n## 补充校正结果',1)
report+=f"\n最终验证：48/48行完整，16个c=1正式对照；超胞相对差最大{maxrel:.9g}，c=1最大{maxc1:.9g}。\n"
if (E/'C16-check.csv').exists():
 crows=list(csv.DictReader((E/'C16-check.csv').open()));cbatches={}
 for k in [1,4]:
  batches=json.loads((C/f'refined-C16-k{k}-modules.json').read_text());assert len(batches)==16//k
  split_path=Path(json.loads((E.parent/'supercell-size-test-20261015-v1/control/models.json').read_text())[0]['split']);split=json.loads(split_path.read_text());input_ids=sorted(split.get('validate',split.get('validation')))[:16]
  groups=[[str(input_ids[int(index)]) for index,count in b['node_structure_counts'].items() if int(index)>=0] for b in batches]
  assert all(len(g)==k for g in groups);assert len({sid for group in groups for sid in group})==16
  assert all(count==27 for b in batches for index,count in b['node_structure_counts'].items() if int(index)>=0)
  cbatches[str(k)]={'groups':groups,'basis':'captured global_batch index counts, mapped to graph record order reconstructed from unchanged split and refined.py','input_structure_ids':list(map(str,input_ids))}
  for row in crows:
   if int(row['k'])==k:row['actual_batch_structures']=json.dumps(next(g for g in groups if row['structure_id'] in g))
 with (E/'C16-check.csv').open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(crows[0]));wr.writeheader();wr.writerows(crows)
 (C/'C16-batches.json').write_text(json.dumps(cbatches,indent=2)+'\n')
 report+='\nC16运行收据按实际global_batch标签计数并映射到未变split重建的输入图记录顺序确认：k=1的16个batch各1个真实结构；k=4的4个batch各4个真实结构，无不足batch，全部16个结构各出现一次。实际分组见control/C16-batches.json，逐结构表已附分组。\n'
completion=json.loads((E/'completion.json').read_text());assert completion['status']=='complete' and completion['sha256_unchanged']
before=json.loads((C/'sha256-before.json').read_text());after=json.loads((C/'sha256-after.json').read_text());assert before==after
completion['sha256_result']={'unchanged':True,'files':len(before),'before_manifest_sha256':hashlib.sha256((C/'sha256-before.json').read_bytes()).hexdigest(),'after_manifest_sha256':hashlib.sha256((C/'sha256-after.json').read_bytes()).hexdigest()}
completion['coverage']={'layer_calls':len(rows),'fix_checks':len(checks),'c1_checks':16,'max_supercell_relative_difference':maxrel,'max_c1_relative_difference':maxc1,'all_size_passed':maxrel<=1e-10,'C16_rows':len(list(csv.DictReader((E/'C16-check.csv').open()))) if (E/'C16-check.csv').exists() else 0}
completion['scratch_cleanup']={'issued_by':'job.py finally block after writing complete/unchanged receipt','independently_verified_after_job':False,'note':'No post-deletion receipt was emitted; do not claim independent verification of node-local deletion.'}
refined=json.loads((C/'refined-done.json').read_text());completion['peak_local_bytes']=max(completion['peak_local_bytes'],refined['peak']);completion['refined']=refined
completion['write_scope_incident']=json.loads((C/'generated-cache-removal.json').read_text())
report+='\n写入范围事件：旧workflow导入曾覆盖MPLCONFIGDIR，首轮新建旧实验control/mpl/fontlist-v3.11.0.json；已更正环境，并核实、删除仅由本任务产生的可再生字体缓存。详情见control/generated-cache-removal.json；结束清单须与开始完全一致。\n'
completion['scheduler_log_exception']=['/share/lws/slurm/supercell-residual-source-22617.out','/share/lws/slurm/supercell-residual-source-22617.err']
completion['resources']={'cpus':8,'memory':'32G','time_limit':'04:00:00','excluded_node':'qdd10nb24a01g1','gpu_allocated':False}
accounting=subprocess.run(['sacct','-j','22617','--format=JobID,State,Elapsed,MaxRSS,AllocTRES','-P'],text=True,capture_output=True)
completion['slurm_accounting']={'available':accounting.returncode==0,'stdout':accounting.stdout,'stderr':accounting.stderr}
controller=subprocess.run(['scontrol','show','job','22617'],text=True,capture_output=True)
completion['scheduler_final_query']={'stdout':controller.stdout,'stderr':controller.stderr,'returncode':controller.returncode}
completion['slurm_peak_sample']=(C/'slurm-peak-space.txt').read_text()


assert (accounting.returncode==0 and any(line.startswith('22617|COMPLETED|') for line in accounting.stdout.splitlines())) or (controller.returncode!=0 and 'Invalid job id' in controller.stderr), 'Allocation still active or termination not known'
log_moves=[]
for suffix in ['out','err']:
 src=Path(f'/share/lws/slurm/supercell-residual-source-22617.{suffix}');dst=C/f'slurm-22617.{suffix}';assert src.exists() and not dst.exists();digest=hashlib.sha256(src.read_bytes()).hexdigest();size=src.stat().st_size;shutil.move(src,dst);assert hashlib.sha256(dst.read_bytes()).hexdigest()==digest;log_moves.append(dict(original=str(src),retained=str(dst),bytes=size,sha256=digest))
(C/'scheduler-log-relocation.json').write_text(json.dumps(log_moves,indent=2)+'\n');completion['scheduler_log_relocation']=log_moves;completion['scheduler_logs_finally_within_experiment']=True
report+='\n站点强制重定向产生的两份本任务Slurm日志，在作业完全结束后已逐文件校验SHA256并移入本实验control/slurm-22617.out、control/slurm-22617.err，原外部路径不再保留本任务新文件。操作收据见control/scheduler-log-relocation.json。\n'

report+='\nSlurm记账数据库在收尾时不可连接，不能提供最终sacct退出状态或最终MaxRSS；已有运行期资源分配快照、内存采样、作业内完成收据及调度器不再保留该作业的查询结果。scratch删除由job.py在完成收据之后执行，但未额外写删除后收据，故不能独立证明删除结果。\n'
report+=f"\n结束保护校验：{len(before)}个文件SHA256全部一致。作业耗时{completion['elapsed_seconds']/60:.2f}分钟；记录的节点本地峰值{completion['peak_local_bytes']/2**30:.3f}GiB。\n"
report+='\n### 分母公式与C步适用范围\n\n每扇区p的q[e,p]=(1/Kp)×Σ块(Σ通道/分量 x²/(2l+1))，Qreal=Σ真实行q，Qpad=Σ填充行q。原始输出是x/sqrt(Qreal+Qpad)，本次校正等价于用sqrt(Qreal/c_real+Qpad_3x3)作分母。c_real仅按global_edges_batch经排序后的非负标签真实行计数；所有正式超胞与混合完整batch的shape倍数和真实倍数一致，c=1分支直接保留原输出。\n\n最终超胞表使用同模型同结构的独立3×3前向参考；C16额外验证仍使用G160-long结构103参考，k=1因c=1不做变换。混合磁构型的真实平方和取batch平均，所以不要求与逐结构k=1逐位相同。\n'
if (E/'C16-check.csv').exists():
 cs=list(csv.DictReader((E/'C16-check.csv').open()));v1={r['structure_id']:float(r['hopping_MAE_u_eV']) for r in cs if r['k']=='1'};v4={r['structure_id']:float(r['hopping_MAE_u_eV']) for r in cs if r['k']=='4'}
 med1=statistics.median(v1.values());med4=statistics.median(v4.values());report+=f"\nC16的hopping中位数增幅{(med4/med1-1)*100:.6g}%，最大逐结构MAE变化{max(abs(v4[s]-v) for s,v in v1.items()):.8g}μeV；k=1最大{max(v1.values()):.8g}μeV、k=4最大{max(v4.values()):.8g}μeV。误差回到k=1的量级，但不是逐结构完全相等，也不宣称混合batch达到超胞逐位一致目标。\n"
completion['preservation_readonly_scope']='Before/after SHA256 for both old experiments, all used source model trees, graph, splits. HANDOFF not edited.'
(E/'report.md').write_text(report)
completion['peak_share_bytes']=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());completion['share_allocated_bytes_at_final']=sum(p.stat().st_blocks*512 for p in E.rglob('*') if p.is_file());completion['space_measurement']='Local logical file bytes sampled after each inference before generated-file cleanup; share logical total at final (largest retained statistics set), plus allocated blocks at final. OS/cgroup memory is in Slurm accounting.';completion['report_sha256']=hashlib.sha256((E/'report.md').read_bytes()).hexdigest()
(E/'completion.json').write_text(json.dumps(completion,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(completion['coverage'],indent=2))
