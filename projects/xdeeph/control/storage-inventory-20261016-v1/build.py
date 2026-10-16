from pathlib import Path
from collections import defaultdict,Counter
import csv,gzip,json,os,re,time,hashlib,subprocess,datetime
R=Path('/share/lws/projects/xdeeph');W=Path('/share/lws');B=Path(__file__).parent.resolve();O=R/'control/storage-inventory-20261012-v1'
J=lambda p:json.loads(p.read_text())
C=['a 原始推理输出','b 输入图','c 模型副本','d 缓存','e 运行环境','f checkpoint原件和训练状态','g 分析结果','h 其它']
dirs=J(B/'directories.json');checks=J(B/'analysis-checks.json');regen=J(B/'regeneration-checks.json');deps=J(B/'dependency-paths.json');reserve=J(B/'regeneration-reserved-paths.json');models={r['copy']:r for r in J(B/'model-copy-verification.json')};csvs=J(B/'evidence-csv.json')
# Dependencies/reserved source aliases are resolved as well as matched literally.
depdir={p for p in deps if Path(p).is_dir() and p not in [str(R),str(W),'/data','/share']};depfile=set(deps)-depdir
resdirs={p for p in reserve if Path(p).is_dir()};resfiles=set(reserve)-resdirs
# Only cache namespaces, not package or environment folders, can become cache candidates.
def ancestor_match(p,ds):
 q=p
 while q!='/' and q:
  if q in ds:return q
  q=os.path.dirname(q)
 return ''
def dependency(p):return p if p in depfile else ancestor_match(p,depdir)
def reserved(p):return p if p in resfiles else ancestor_match(p,resdirs)
def experiment(p):
 if not p.startswith(str(R)+'/'):return p
 a=Path(p).relative_to(R).parts
 return str(R.joinpath(*a[:3 if a[0]=='results' else 2]))
def source_model(p):
 m=re.search(r'/(params|states)/',p)
 return p[:m.start()] if m else ''
def orig(p,g,cat):
 if cat==C[7] and (p.startswith(str(R/'tmp/jax')+'/') or p.startswith(str(R/'tmp/v3-gated-evaluation/jax')+'/')) and (Path(p).name.endswith(('-cache','.textproto')) or 'xla_gpu_per_fusion_autotune_cache_dir' in p):return C[3]
 if cat==C[2] and '/outputs/' in g and '/runtime-model' not in g and '/points/' not in g:return C[5]
 return cat
# Existing complete audit structures from both previous authorized cleanups are always retained.
audits={}
for file in ['a-class-audit-samples-20261010.csv','raw-output-audit-samples-20261012.csv']:
 for row in csv.DictReader((R/'control/cleanup'/file).open()):audits[row['path']]=row
# Reports and later experiment references, excluding inventory/cleanup discussions as scientific evidence.
texts=J(B/'evidence-texts.json');docs={p:t for p,t in texts.items() if p.endswith('.md') and not any(x in p for x in ['/storage-inventory-','/cleanup/','/github-sync/','/repository-reviewed/'])};del texts
roots=set(experiment(p) for p,*_ in J(B/'groups.json'));refs={};analysis_evidence={}
for root in roots:
 rel=root.removeprefix(str(R)+'/');token=Path(root).name
 reports=[p for p,t in docs.items() if p.startswith(root+'/') and len(t.strip())>0]
 external=[p for p,t in docs.items() if not p.startswith(root+'/') and (rel in t or len(token)>12 and token in t)] if root.startswith(str(R)+'/') else []
 refs[root]=dict(reports=reports,external=external)
 plans=[]
 for base in [Path(root),Path(root)/'control']:
  if base.is_dir():
   for name in ['plan.json','tasks.json','job-plan.json','manifest.json','models.json','experiment.json','analysis-definition.json']:
    pp=base/name
    if pp.is_file() and pp.stat().st_size<10*2**20:
     try:
      ob=J(pp);plans.append(dict(path=str(pp),list_items=len(ob) if isinstance(ob,list) else None,keys=list(ob)[:15] if isinstance(ob,dict) else []))
     except Exception:pass
 analysis_evidence[root]=dict(reports=reports,plans=plans,csv=[dict(path=p,rows=c['rows'],statuses=c.get('statuses',{})) for p,c in csvs.items() if p.startswith(root+'/')],assessment=checks.get(root,{}).get('note','计划任务和最终结果尚未逐项核实，标不确定'))
(B/'analysis-directory-evidence.json').write_text(json.dumps(analysis_evidence,ensure_ascii=False,indent=2))
(B/'references.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2));del docs
# Validate sources, split paths and model payload presence for previously defined rebuilds.
for root,v in regen.items():
 for p in v.get('sources',[]):
  if Path(p).is_dir() and not any(Path(p).glob('params/*/epoch_*')):v['ok']=False;v.setdefault('issues',[]).append('模型params未找到epoch: '+p)
 for a in v.get('current_dependencies',[]):
  if not a['exists']:v.setdefault('issues',[]).append('来源缺失: '+a['path'])
(B/'regeneration-checks.json').write_text(json.dumps(regen,ensure_ascii=False,indent=2))
reuse_large=(B/'large-directory-categories.csv').exists()
large={p for p,v in dirs.items() if v[0]>=2**30 or v[1]>=20000};lc=defaultdict(lambda:[0,0]);cats=defaultdict(lambda:[0,0,0]);agg={};audit_seen=[];wide=[0,0,0];whole=[0,0,0];file_plan=[];seen_inode=set()
def entry(g,cat):
 return agg.setdefault((g,cat),dict(size=0,files=0,logical=0,physical=0,linked_bytes=0,linked_files=0,unique_files=0,dep=Counter(),reserved=Counter(),audit_bytes=0,audit_files=0,ext=Counter(),examples=[],known_cache_files=0))
with gzip.open(B/'files.tsv.gz','rt') as f:
 for i,row in enumerate(csv.DictReader(f,delimiter='\t')):
  p=row['path'];g=row['group'];cat=orig(p,g,row['category']);size=int(row['allocated_bytes']);logical=int(row['bytes']);nlink=int(row['nlink']);phys=int(row['physical_bytes']);v=entry(g,cat);uk=row['inode'];is_unique=nlink<=1 or uk not in seen_inode
  if nlink>1:seen_inode.add(uk)
  v['unique_files']+=is_unique
  v['known_cache_files']+=any(t in p.lower() for t in ['jax-cache','jax_cache','jax_jit_cache','jax-compilation','shared-training-cache','/__pycache__/','/pycache/']);v['size']+=size;v['files']+=1;v['logical']+=logical;v['physical']+=phys;v['linked_bytes']+=size if nlink>1 else 0;v['linked_files']+=nlink>1
  dep=dependency(p);res=reserved(p)
  if dep:v['dep'][dep]+=1
  if res:v['reserved'][res]+=1
  if p in audits:v['audit_bytes']+=size;v['audit_files']+=1;audit_seen.append([p,size,audits[p].get('model',''),audits[p].get('structure','')])
  v['ext'][Path(p).suffix or '(无后缀)']+=size
  if len(v['examples'])<4:v['examples'].append(p)
  cats[cat][0]+=size;cats[cat][1]+=1;cats[cat][2]+=phys
  whole[0]+=size;whole[1]+=1;whole[2]+=phys
  if p.startswith(str(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs')+'/'):
   wide[0]+=size;wide[1]+=1;wide[2]+=size if cat==C[0] else 0
  q='' if reuse_large else os.path.dirname(p)
  while q.startswith(str(W)):
   if q in large:a=lc[(q,cat)];a[0]+=size;a[1]+=1
   q=os.path.dirname(q)
  if i%250000==0:print('aggregate',i,flush=True)
fields=['路径','类别','大小字节','大小GiB','文件数','所属实验','分析是否完整','引用它的报告','是否被作业依赖','能否重新生成','重新生成耗时估算','建议','理由','可腾字节','可腾GiB','可腾文件数','审计保留字节','审计保留文件数','生成脚本','checkpoint和原始数据来源','依赖证据','其它类型说明','路径占用字节','文件路径数','路径占用GiB']
rows=[]
for (g,cat),v in agg.items():
 own=experiment(g)
 special=str(R/'experiments/bs1-test-remeasure-20261010/run-20261011')
 checkroot=g if g in checks else own
 if g.startswith(special):checkroot=special
 check=checks.get(checkroot,{})
 if not check and '/wide-pilot' in g:check=checks.get(str(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot'),{})
 complete=check.get('complete',False)
 ref=refs.get(own,{})
 state=('完整（计划定义及结果重新核验）' if complete else '不确定：未核实计划与最终结果逐项对应')
 if own in [str(R/'experiments/cri3-exchange-j-20261016-v1'),str(R/'experiments/accuracy-vs-paper-20261016-v1')]:state='未完成：当前运行/排队实验'
 citation='; '.join(dict.fromkeys(([check['report']] if check.get('report') else [])+ref.get('reports',[])[:5]+ref.get('external',[])[:5])) or '未找到明确报告引用'
 r=regen.get(checkroot,regen.get(own,{}));can='不确定：生成入口/完整来源未核实';estimate='无可靠计时，无法估算';script='';sources='';suggestion='不确定';reason='未完整核实来源与用途，不按目录名猜测可删';free=0;count=0;ar=v['audit_bytes'];af=v['audit_files']
 if cat==C[5]:suggestion='不能删';reason='checkpoint原件/原始训练状态，强制保留';can='不适用：禁止通过重训替代保留'
 elif cat==C[6]:suggestion='不能删';reason='CSV、JSON、报告、汇总、图或分析数组，保留科学结果';can='不适用：结果与汇总强制保留'
 elif cat==C[4]:suggestion='不能删';reason='已安装环境、运行依赖或tmp中的运行环境，强制保留';can='不适用：环境保留'
 elif cat==C[7]:suggestion='不能删';reason='配置、训练/推理日志、脚本、文档或来源不明的其它文件，整行保守保留';can='不确定/不适用'
 elif cat==C[2]:
  m=models.get(g,{})
  if '全部逐文件SHA256相同' in m.get('status','') and m.get('original') and Path(m['original']).is_dir():
   can='是：本轮params/states逐文件SHA256与原件完全一致';sources=m['original'];estimate='只需复制原件，无需训练/推理；未记录复制耗时';script='Python shutil.copytree / cp（只描述，不执行）';suggestion='可删';reason='本轮SHA256确认模型payload完全相同；配置/日志不在此类别；原件保留';free=v['size']-v['linked_bytes'];count=v['files']-v['linked_files']
  else:suggestion='不能删';reason='无法确认是完整相同副本，或原件缺失：'+m.get('status','未匹配原件');sources=m.get('original','')
 elif cat==C[3]:
  # Isolated known compilation/bytecode caches only; unknown shared caches remain uncertain.
  known=v['known_cache_files']==v['files']
  if known:
   suggestion='可删';reason='独立JAX编译/Python字节码缓存；已排除当前作业、正式来源和已装环境依赖';can='是：由保留的脚本、环境及模型在首次运行时重建';estimate='首次运行重编译；没有独立编译计时，无法可靠估算';script=r.get('script','');
   if not script:
    candidates=[R/'control'/Path(own).name/n for n in ['task.py','run_job.py','run_data.py','run.py','prepare.py']]+[Path(own)/n for n in ['infer.py','inference.py','run.py','prepare.py']]
    script='; '.join(str(p) for p in candidates if p.is_file()) or '由对应保留的Python源文件/训练入口自动重建，具体命令未核实'
   free=v['size']-v['linked_bytes'];count=v['files']-v['linked_files']
  else:suggestion='不确定';reason='共享/包管理缓存用途不能仅按名称判断；未确认所有消费者和离线安装源';can='不确定：未核实是否含唯一离线包/下载来源'
 elif cat in [C[0],C[1]]:
  script=r.get('graphscript' if cat==C[1] else 'script','');sources='; '.join(r.get('sources',[])+r.get('graphs',[]));estimate=r.get('graph_time' if cat==C[1] else 'time',estimate)
  if r.get('ok'):
   can='是：生成脚本、checkpoint及源图/原始数据本轮重新核对仍在'
   if complete:
    if cat==C[1]:suggestion='可删';reason='分析与计划已复核，扰动图可由保留的源图/模型/脚本重建';free=v['size']-v['linked_bytes'];count=v['files']-v['linked_files']
    elif v['audit_files'] and v['audit_files']==v['files']:suggestion='不能删';reason='当前只剩上次逐模型保留的完整结构审计输出，不再计算可腾空间'
    elif v['audit_files']:
     suggestion='保留一个审计样本后可删';reason='分析和重建来源已核实；继续保留既有每模型完整结构及全部扰动审计输出';free=max(0,v['size']-v['audit_bytes']-v['linked_bytes']);count=max(0,v['files']-v['audit_files']-v['linked_files'])
    else:reason='分析虽完整，但本轮尚未逐模型核实完整结构审计覆盖，保留原始输出'
   else:reason='生成来源在，但结果与计划尚未逐项核实，不能认定分析完整'
  else:
   reason='未核实完整生成来源/分析计划，或来源缺失，原始输出和输入图先保留'
   if r and not r.get('ok'):suggestion='不能删';reason='已知生成链存在缺失/不兼容，不能确认能够再生成；'+ '; '.join(r.get('issues',[])[:3])
 # Dependency and regeneration-source protections override candidate decisions.
 jobdep='是：'+ '; '.join(v['dep'].keys()) if v['dep'] else '未发现：当前队列及已读取脚本/配置范围'
 if v['dep']:
  suggestion='不能删';reason='被当前作业/正式来源/已安装环境依赖；'+reason;free=count=0
 if v['reserved']:
  suggestion='不能删';reason='是其它候选重建时需要保留的来源；'+reason;free=count=0
 if g.startswith(str(R/'datasets')) or g.startswith(str(R/'methods')) or g.startswith('/data/'):
  suggestion='不能删';reason='原始图/数据、dataset split或方法文档，强制保留';free=count=0
 if cat==C[3] and suggestion=='可删' and '具体命令未核实' in script:
  suggestion='不确定';reason='缓存类型已确认，但具体生成脚本/checkpoint/源图尚未完整对上；不计本轮可腾';can='不确定：未完成生成来源映射';free=count=0
 if cat==C[3] and g in [str(R/'tmp/jax'),str(R/'tmp/v3-gated-evaluation')]:
  suggestion='不确定';reason='已确认是旧JAX编译/自动调优缓存；生成入口及所有checkpoint来源未逐一核实（v3存在缺失原件），本轮不计可腾';can='不确定：缺少逐缓存来源映射';free=count=0
 if v['linked_files']:
  reason+=f'；{v["linked_files"]}个硬链接路径未计可腾空间（避免原件/共享链接仍在造成虚报）'
 if free==0 and suggestion in ['可删','保留一个审计样本后可删']:
  suggestion='不能删';reason+='；扣除审计/硬链接后没有确认可释放空间'
 info='; '.join(f'{k}: {x/2**30:.3f} GiB' for k,x in v['ext'].most_common(6))+'; 示例: '+'; '.join(v['examples'][:2])
 vals=[g,cat,v['physical'],round(v['physical']/2**30,6),v['unique_files'],own,state,citation,jobdep,can,estimate,suggestion,reason,free,round(free/2**30,6),count,ar,af,script,sources,'; '.join(list(v['dep'])+list(v['reserved'])),info,v['size'],v['files'],round(v['size']/2**30,6)]
 rows.append(dict(zip(fields,vals)))
rows.sort(key=lambda r:-r['路径占用字节'])
with (B/'candidates.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
with (B/'category-summary.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['类别','路径占用字节','文件路径数','去重占用字节']);w.writerows([[c,*v] for c,v in sorted(cats.items(),key=lambda kv:-kv[1][0])])
if not reuse_large:
 with (B/'large-directory-categories.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['目录','类别','占用字节','文件数']);w.writerows([[p,c,*v] for (p,c),v in sorted(lc.items(),key=lambda kv:-kv[1][0])])
with (B/'audit-existing.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','allocated_bytes','model','structure']);w.writerows(audit_seen)
summary=dict(total_bytes=whole[0],total_files=whole[1],unique_bytes=whole[2],wide_jobs_bytes=wide[0],wide_jobs_files=wide[1],wide_jobs_raw_bytes=wide[2],checkpoint_payload_bytes=cats[C[5]][0],checkpoint_payload_files=cats[C[5]][1],checkpoint_directory=dirs.get(str(R/'checkpoints')))
for tag in ['可删','保留一个审计样本后可删','不确定','不能删']:
 rr=[r for r in rows if r['建议']==tag];summary[tag]=dict(bytes=sum(r['可腾字节'] for r in rr),files=sum(r['可腾文件数'] for r in rr),rows=len(rr),occupied_bytes=sum(r['大小字节'] for r in rr),path_bytes=sum(r['路径占用字节'] for r in rr))
(B/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
validation=dict(sum_rows_bytes=sum(r['大小字节'] for r in rows),sum_rows_files=sum(r['文件数'] for r in rows),snapshot_total_bytes=whole[0],snapshot_total_files=whole[1],snapshot_unique_bytes=whole[2],nonoverlapping=sum(r['大小字节'] for r in rows)==whole[2],scan_errors=J(B/'scan-errors.json'),candidate_rows_with_dependency=[r['路径'] for r in rows if r['可腾字节'] and r['依赖证据']])
(B/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

# Produce a reviewable per-file list. Never treat a candidate row as recursive directory deletion.
index={(r['路径'],r['类别']):r for r in rows};planbytes=planfiles=0;forbidden=[]
with gzip.open(B/'candidate-files.tsv.gz','wt',compresslevel=1) as out,gzip.open(B/'files.tsv.gz','rt') as inp:
 w=csv.writer(out,delimiter='\t');w.writerow(['path','category','group','allocated_bytes','suggestion'])
 for f in csv.DictReader(inp,delimiter='\t'):
  p=f['path'];g=f['group'];c=orig(p,g,f['category']);r=index[(g,c)]
  if not r['可腾字节'] or int(f['nlink'])>1 or p in audits:continue
  assert not dependency(p) and not reserved(p)
  if c not in C[:4]:forbidden.append(p)
  w.writerow([p,c,g,f['allocated_bytes'],r['建议']]);planbytes+=int(f['allocated_bytes']);planfiles+=1
expected_bytes=sum(r['可腾字节'] for r in rows);expected_files=sum(r['可腾文件数'] for r in rows)
validation.update(file_plan_bytes=planbytes,file_plan_files=planfiles,expected_free_bytes=expected_bytes,expected_free_files=expected_files,file_plan_matches=planbytes==expected_bytes and planfiles==expected_files,forbidden_candidates=forbidden)
(B/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
assert validation['file_plan_matches'] and not forbidden
print('FILE PLAN VALID',planbytes,planfiles,flush=True)
