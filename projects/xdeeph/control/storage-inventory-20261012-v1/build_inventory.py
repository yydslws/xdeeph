from pathlib import Path
import json,gzip,csv,os,re,datetime,subprocess
from collections import defaultdict,Counter
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
J=lambda n:json.loads((B/n).read_text())
checks=J('analysis-checks.json');texts=J('evidence-texts.json');jsons=J('evidence-json.json');csvs=J('evidence-csv.json');deps=J('dependency-paths.json');formal=J('formal-regeneration.json')
CATS=['a 原始推理输出','b 输入图','c 模型副本或原始训练状态','d 缓存和运行环境','e 分析结果','f 其它']
active=[str(R/p) for p in ['experiments/nibr2-double-long-20261011-v1','experiments/j-error-decomposition-20261012-v2','experiments/cri3-wide-degrees-20261012-v1']]
# Directory variables referring only to a project/import base are not a claim that every file is read.
depfiles={};depdirs={}
for p,s in deps.items():
 if p in [str(R),'/share/lws','/data','/share','/tmp']:continue
 try:
  if Path(p).is_file():depfiles[p]=s;depfiles[str(Path(p).resolve())]=s
  elif Path(p).is_dir() and any(t in p for t in ['/runtime','/model','/params','/states','/graph','cache','/training','/code']):depdirs[p]=s
 except OSError:pass
# Protect transitive source checkpoints and input graphs required by the proposed regenerations.
reserve=set();regen={};gencheck=[]
focus=J('focus-runtime-sources.json')
ref=str(R/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1');rob=str(R/'results/NiBr2/robust-implied-exchange-20261010-v1');fp=str(R/'experiments/fp64-mechanism-20261009');bs=str(R/'experiments/bs1-test-remeasure-20261010');wide=str(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot');cp=str(R/'results/summaries/checkpoint-learning-20261010-v1')
for root,token,script,graphscript in [(ref,'reference-bootstrap','control/reference-bootstrap-multicurve-20261009-v1/run_job.py','control/reference-bootstrap-multicurve-20261009-v1/prepare_bootstrap.py'),(rob,'robust-implied','control/robust-implied-exchange-20261010-v1/run_data.py','control/robust-implied-exchange-20261010-v1/prepare.py')]:
 rows=[x for x in focus if token in x['plan']];sources=[x['source'] for x in rows];graphs=[]
 if root==ref:
  graphs=[str(R/'results/NiBr2/energy-validation-x64in-20261009-v1/inputs/validation/graph/NiBr2-x64-validation.infer-HSwithM.memory.npz')]
  for entry in jsons[str(R/'control/reference-bootstrap-multicurve-20261009-v1/job-plan.json')]:
   if entry.get('reference_manifest'):graphs.append(jsons[entry['reference_manifest']]['combined_graph'])
  graphs.append(jsons[str(R/'control/energy-validation-20261009-v1/energy-plan.json')]['circle_graph'])
  for x in rows:
   if x.get('graph'):graphs.append(x['graph'])
 else:graphs=[str(R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz')]
 reserve.update(sources+graphs);hours=sum(rt['seconds'] for x in rows for rt in x['runtimes'] if rt['seconds'] is not None)/3600
 ok=all(x['source_exists'] and x['epochs'] for x in rows) and all(Path(p).exists() for p in graphs) and (R/script).exists() and (R/graphscript).exists()
 regen[root]=dict(ok=ok,script=str(R/script),graphscript=str(R/graphscript),sources=sources,graphs=graphs,time=f'原回执CPU每任务4线程，推理任务时间合计{hours:.2f}小时；不含能谱分析；并行墙钟依资源而定',graph_time='CPU生成；原记录无独立生成计时，无法可靠估算',notes='入口含mkdir/提交逻辑，重建需复制到新目录并只调用准备/推理入口，不能原地重跑准备脚本')
for root,v in formal.items():
 reserve.update(x['source'] for x in v['sources']);reserve.update(x['model'] for x in v['sources']);reserve.update(x['split'] for x in v['sources'] if x.get('split'))
 regen[root]=dict(ok=v['all_sources_exist'] and Path(v['generator']).exists(),script=v['generator'],graphscript=v['generator'],sources=[x['model'] for x in v['sources']],graphs=[x['source'] for x in v['sources']],time=f'原任务运行时间合计{v["task_hours"]:.2f}小时；GPU/CPU混合详见formal-regeneration.json，重编译会增加时间',graph_time='CPU准备；未单独计时，无法可靠估算',notes='保留全部来源manifest、split、原始图和模型')
fsources=J('fp64-generation-source-check.json');reserve.update(x['path'] for x in fsources if x['key'] in ['runtime_model','runtime_model_path','source_cache','graph'] and '/fp64-mechanism-' not in x['path']);ft=J('other-runtime-evidence.json')[str(Path(fp).relative_to(R))]
regen[fp]=dict(ok=all(x['exists'] for x in fsources),script=str(R/'experiments/fp64-mechanism-20261009/inference.py'),graphscript=str(R/'experiments/fp64-mechanism-20261009/inference.py'),sources=[x['path'] for x in fsources if 'model' in x['key']],graphs=[x['path'] for x in fsources if x['key'] in ['source_cache','graph'] and '/fp64-mechanism-' not in x['path']],time=f'5个原GPU任务运行时间合计{ft["task_hours"]:.2f}小时（约23分钟）；不含准备/编译；CPU重跑无同协议计时，未知',graph_time='CPU准备，未单独计时；源图均在',notes='scaling四个任务各420状态、crossing1616状态；crossing只一个结构，全部原输出作审计保留')
for root in [bs,bs+'/run-20261011']:
 manifest=jsons.get(root+'/manifest.json',{});models=manifest.get('models',[]);sources=[x.get('model_path') for x in models if x.get('model_path')];reserve.update(sources)
 # Only the 3 compatible target models and 2 calibration models were actually reproducible.
 successful=[x for x in models if not 'historical' in x.get('name','') and not 'historical' in x.get('identity','')]
 ok=bool(successful) and all(Path(x['model_path']).exists() for x in successful)
 regen[root]=dict(ok=ok,script=root+'/infer.py',graphscript=root+'/prepare.py',sources=[x['model_path'] for x in successful],graphs=[str(R/'datasets/CrI3-graph/CrI3-mag.train-HwithM.memory.npz'),str(R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz')],time='回执无统一started/finished；需从具体deepx.log估算，当前不报猜测数字；13历史模型不能用现环境恢复',graph_time='CPU merge_graph；无独立计时',notes='仅成功8个推理组可考虑；13失败历史模型仍不能删')
 reserve.update(regen[root]['graphs']);regen[root]['ok'] &= all(Path(p).exists() for p in regen[root]['graphs'])
# checkpoint learning raw is now predominantly retained audit samples; never assume all model arrays disposable.
regen[cp]=dict(ok=False,script=str(R/'control/checkpoint-learning-20261010-v1/task.py'),graphscript='',sources=[],graphs=[],time='66 point回执需按精确入口和epoch复核；本轮不认定原始输出可删',graph_time='不确定',notes='模型副本独立SHA256判断')
(B/'regeneration-checks.json').write_text(json.dumps(regen,ensure_ascii=False,indent=2));(B/'regeneration-reserved-paths.json').write_text(json.dumps(sorted(reserve),ensure_ascii=False,indent=2))
def under(p,q):return p==q or p.startswith(q+'/')
def dependency(p):
 if any(under(p,d) for d in active):return '是：当前活动实验目录'
 if p in depfiles:return '是：作业脚本/参数/结束保护哈希会读取'
 for d in depdirs:
  if under(p,d):return '保守保留：活动入口静态引用目录 '+d
 return ''
def reserved(p):return next((d for d in reserve if under(p,d)),None)
def owner(p,original):
 for root in [bs+'/run-20261011',wide]:
  if under(p,root):return root
 return original
agg=defaultdict(lambda:dict(bytes=0,size=0,files=0,dependent=0,reserved=0,links=0,examples=[],suffixes=Counter(),raw=[],cache_files=0));cfiles=defaultdict(list);allsize=0;filecount=0;linkrows=[]
with gzip.open(B/'files.tsv.gz','rt') as f:
 next(f)
 for line in f:
  a=line.rstrip('\n').split('\t',7);size,blocks,mtime,ino,nlink,cat,own,p=a;size=int(size);allocated=int(blocks)*512
  if not p.startswith(tuple(str(R/x)+'/' for x in ['results','experiments','control','tmp'])):continue
  own=owner(p,own);cat=CATS['abcdef'.index(cat[0])];low=p.lower();name=Path(p).name
  if cat==CATS[5] and name.endswith(('.npy','.npz')):
   if any(x in name for x in ['raw-batch','raw-predict','prewrite','output-']):cat=CATS[0]
   else:cat=CATS[4] # compact matrices, packed diagnostic arrays, eigenvalues and fits remain protected analysis/audit
  if cat==CATS[5] and any(x in low for x in ['/pip-cache/','/runtime/','/venv/','/env/']):cat=CATS[3]
  if cat==CATS[2]:
   m=re.search(r'/(params|states)/',p);model=p[:m.start()] if m else str(Path(p).parent);cfiles[model].append((p,size,allocated,dependency(p),int(nlink)))
  k=(own,cat);v=agg[k];v['bytes']+=size;v['size']+=allocated;v['files']+=1;v['dependent']+=bool(dependency(p));v['reserved']+=bool(reserved(p));v['links']+=int(nlink)>1;v['cache_files']+=any(t in low for t in ['.jax_jit_cache/','/jax-cache/','/jax_cache/','/shared-training-cache/','/shared-jax-cache/','/shared-new-jax-cache/','/new-jax-cache/','/__pycache__/','/pycache/']);v['suffixes'][Path(p).suffix or '(无后缀)']+=allocated
  if len(v['examples'])<5:v['examples'].append(p)
  if cat==CATS[0]:v['raw'].append((p,allocated,size,int(nlink)))
  if int(nlink)>1:linkrows.append(dict(path=p,inode=ino,nlink=nlink,bytes=allocated,experiment=own,category=cat))
  allsize+=allocated;filecount+=1
# Pick one full source structure per model; retain every perturbation/profile/scale for that structure.
def raw_group(p,own):
 rel=p[len(own)+1:];parts=rel.split('/')
 if own in [ref,rob]:return own+'/'+parts[0]+'/'+parts[1]
 if own==fp:
  if parts[0]=='scaling':return own+'/'+ '/'.join(parts[:3])
  return own+'/crossing'
 if own.startswith(bs):
  if parts[0]=='jobs':return own+'/jobs/'+re.sub(r'--bs\d+.*$','',parts[1])
 if '/outputs/' in p:return p.split('/outputs/')[0].split('/jobs/')[0] if own in formal else p.split('/outputs/')[0]
 return str(Path(p).parent)
def source_id(p):
 parts=Path(p).parts
 if 'dft' in parts:state=parts[parts.index('dft')+1]
 else:state=Path(p).parent.name
 chunks=state.split('__')
 for x in chunks:
  if re.fullmatch(r'\d+(?:_\d+)?',x):return x
 return chunks[0]
audit=defaultdict(lambda:defaultdict(list))
for (own,cat),v in agg.items():
 if cat==CATS[0]:
  for p,n,s,links in v['raw']:audit[(own,raw_group(p,own))][source_id(p)].append((p,n,s,links))
auditkeep={};auditrows=[]
for (own,model),structs in audit.items():
 # Require nonempty Hamiltonian files for the retained audit. All files of the selected structure are kept.
 ids=sorted(structs,key=lambda sid:(-sum(1 for p,n,s,l in structs[sid] if s>0 and 'hamiltonian_pred' in p),sid))
 sid=ids[0];files=structs[sid];auditkeep[(own,model)]=sum(x[1] for x in files)
 auditrows.append(dict(experiment=own,model_or_job=model,structure=sid,files=len(files),bytes=sum(x[1] for x in files),paths=[x[0] for x in files],rule='该模型/任务选一个现存输出最全的源结构，保留所有原始扰动/尺度/profile；不能确认与计划完整匹配时不推荐删除'))
# Compare selected audit coverage with recorded expected state IDs for the focus jobs.
def audit_valid(root):
 if root not in [ref,rob,fp,bs,bs+'/run-20261011'] and root not in formal:return False
 if root in [bs,bs+'/run-20261011']:return True # successful groups verified by completion, failed groups have no accepted HDF5; all surviving structure files kept together
 
 for x in auditrows:
  if x['experiment']!=root:continue
  count=sum('hamiltonian_pred.h5' in p for p in x['paths'])
  expected=1 if root==rob else 219 if root==ref and not 'CrI3-' in x['model_or_job'] else 21 if root==ref else 1616 if root==fp and '/crossing' in x['model_or_job'] else 105 if root==fp else 21
  x['expected_H_files']=expected;x['actual_H_files']=count;x['complete_audit_confirmed']=count>=expected
  if count<expected:return False
 return True
# References are separated into direct report citations and later scripts that consume this experiment.
refs={}
for own in set(k[0] for k in agg):
 token=Path(own).name;local=[p for p,t in texts.items() if p.endswith('.md') and under(p,own)];external=[p for p,t in texts.items() if p.endswith(('.md','.py')) and not under(p,own) and token in t]
 refs[own]=dict(reports=local,external=external)
(B/'references.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
def analysis(own):
 ch=checks.get(own)
 if ch:return ('完整（仅成功子集）' if own.startswith(bs) and ch['complete'] else '完整' if ch['complete'] else '不完整/不确定'),ch['note'],ch['report']
 reports=refs.get(own,{}).get('reports',[]);counts=[(p,v['rows']) for p,v in csvs.items() if under(p,own) and len(Path(p).relative_to(own).parts)<=2]
 note='报告'+('存在且非空' if reports else '未找到')+'；汇总CSV '+str([(Path(p).name,n) for p,n in counts[:5]])+'；没有核实计划任务数与逐任务完成，不能认定完整'
 return '不确定',note,'; '.join(reports[:4])
rows=[]
fields=['路径','类别','大小_字节','大小_GiB','文件数','所属实验','分析是否完整','引用它的报告','是否被作业依赖','能否重新生成','重新生成耗时估算','建议','理由','可腾空间_字节','可腾空间_GiB','保留审计_字节','生成脚本','模型原件或生成依赖','证据文件']
def add(path,cat,v,suggestion,reason,free=0,audit=0,regeninfo=None):
 own=next((x for x in sorted(set(k[0] for k in agg),key=len,reverse=True) if under(path,x)),path);state,note,report=analysis(own);r=regeninfo or regen.get(own,{})
 cite='; '.join([report]+refs.get(own,{}).get('external',[])[:6]);dep='是/保守保留，'+str(v.get('dependent',0))+'个文件；见dependencies.csv' if v.get('dependent') else '当前快照未发现；见脚本与参数静态检查（不是未来永不使用的保证）'
 rows.append(dict(zip(fields,[path,cat,v['size'],round(v['size']/2**30,6),v['files'],own,state,cite,dep,'是（已核对现存依赖）' if r.get('ok') else '不确定/不适用',r.get('graph_time' if cat.startswith('b') else 'time','无可靠耗时记录'),suggestion,reason+'；'+note,free,round(free/2**30,6),audit,r.get('graphscript' if cat.startswith('b') else 'script',''),'; '.join(r.get('sources',[])+r.get('graphs',[])),str(B/'analysis-checks.json')+'; '+str(B/'regeneration-checks.json')])))
for (own,cat),v in agg.items():
 state,note,report=analysis(own);r=regen.get(own,{});suggestion='不确定';reason='';free=0;keep=0
 if cat==CATS[2]:continue # model-specific rows below avoid mixing original states and verified copies
 if cat==CATS[4]:suggestion='不能删';reason='结果CSV/JSON/报告/图及分析数组、compact审计矩阵永久保留；不因位于tmp而例外'
 elif cat==CATS[5]:suggestion='不能删' if any(x in own for x in ['/control/cleanup','/experiments/']) else '不确定';reason='其它主要为'+str(v['suffixes'].most_common(5))+'；含代码、配置、日志、索引等，逐文件未确认可弃；训练配置/日志/split一律不能删'
 elif v['dependent']:suggestion='不能删';reason='包含当前作业读取或结束时哈希校验的文件；整行按保守保留，不把未依赖部分虚算为可删'
 elif v['links']:suggestion='不确定';reason='存在硬链接；必须核对所有链接是否保留，否则删除该目录不一定释放空间'
 elif cat==CATS[0]:
  keep=sum(n for (o,m),n in auditkeep.items() if o==own)
  if state.startswith('完整') and r.get('ok') and audit_valid(own):
   free=max(0,v['size']-keep);suggestion='保留一个审计样本后可删' if free else '不能删';reason='分析行数与计划已核对，源模型/图/生成脚本仍在；每模型保留一个源结构的所有原始扰动输出。'+r.get('notes','')
  else:reason='未完整核实分析、审计覆盖或生成依赖；保持原始输出。'+r.get('notes','')
 elif cat==CATS[1]:
  if v['reserved']:suggestion='不能删';reason='作为当前作业或其他候选的重建源图保留，避免候选一起删除后失去重建链'
  elif state.startswith('完整') and r.get('ok'):
   suggestion='可删';free=v['size'];reason='已保存完整分析；源图、脚本和模型仍在，可CPU重建扰动图；原输入manifest、配置、split均保留。'+r.get('notes','')
  else:reason='生成源/完整任务分析未逐项对上；不能仅凭.npz或graph目录名认定可再生成'
 elif cat==CATS[3]:
  if state.startswith('完整'):
   # Mixed d category may include environments; only caches known from path are allowed.
   if v['cache_files']==v['files']:suggestion='可删';free=v['size'];reason='已完成实验的独立JAX/Python缓存；无当前依赖；重编译/重新import可生成，首次运行更慢'
   else:reason='缓存与运行环境混合，未逐环境核对重装版本和是否共享；保留'
  else:reason='未完成依赖/环境复核；共享环境和活动作业依赖不能删'
 add(own,cat,v,suggestion,reason,free,keep)
# Hash-verifiable c rows are explicitly params/states only, training config/variables remain protected in e/f.
verification=J('model-copy-verification.json') if (B/'model-copy-verification.json').exists() else J('model-hash-progress.json');vm={x['copy']:x for x in verification}
for model,fs in cfiles.items():
 v=dict(size=sum(x[2] for x in fs),files=len(fs),dependent=sum(bool(x[3]) for x in fs));proof=vm.get(model,{});verified='全部' in proof.get('status','');origin=proof.get('original','');dep=v['dependent'] or bool(reserved(model));free=0
 if dep:suggestion='不能删';reason='当前作业/重新生成链依赖的模型或源训练状态必须保留'
 elif verified and origin and Path(origin).exists():suggestion='可删';free=v['size'];reason='params/states所有文件逐个SHA256与原件完全相同；只建议删这两类payload，train.toml/variables/split/日志不在本行；原件 '+origin
 else:suggestion='不能删' if '/outputs/' in model or model.startswith(str(R/'control')+'/') else '不确定';reason=proof.get('status','未找到原件或未完成全量SHA256对比')+'；原始checkpoint/训练状态不能删'
 info=dict(ok=verified,script='',sources=[origin] if origin else [],graphs=[],time='从已保留原件复制；按本次读取吞吐和大小估算，未做实际重建计时')
 add(model,CATS[2],v,suggestion,reason,free,0,info)
(B/'audit-samples.json').write_text(json.dumps(auditrows,ensure_ascii=False,indent=2))
rows.sort(key=lambda x:(-x['大小_字节'],x['路径'],x['类别']))
with (B/'candidates.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
with (B/'category-summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['experiment','category','allocated_bytes','GiB','files','examples'])
 for (own,cat),v in sorted(agg.items(),key=lambda x:-x[1]['size']):w.writerow([own,cat,v['size'],round(v['size']/2**30,6),v['files'],'; '.join(v['examples'])])
with (B/'hardlinks.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['path','inode','nlink','bytes','experiment','category']);w.writeheader();w.writerows(linkrows)
summary=dict(total_scanned_allocated_bytes=allsize,files=filecount,rows=len(rows),experiment_directories=len(set(k[0] for k in agg)),direct_free_bytes=sum(x['可腾空间_字节'] for x in rows if x['建议']=='可删'),audit_free_bytes=sum(x['可腾空间_字节'] for x in rows if x['建议']=='保留一个审计样本后可删'),uncertain_bytes=sum(x['大小_字节'] for x in rows if x['建议']=='不确定'),protected_bytes=sum(x['大小_字节'] for x in rows if x['建议']=='不能删'))
(B/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(summary,flush=True)
