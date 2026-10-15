import os,sys,json,csv,io,zipfile,tomllib,hashlib,shutil,time,fcntl,tempfile,threading,subprocess,socket,ast,math,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np,psutil,tomli_w
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/bs4-model-fix-check-20261016-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
sys.path.insert(0,str(R/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks

def load(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.new');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def fs(p):return json.loads(subprocess.check_output(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
slim=SimpleNamespace(fs=fs)
def npy(z,k):return np.load(io.BytesIO(z.read(k)),allow_pickle=True)
exec((C/'merge.py').read_text())
exec((C/'reservation.py').read_text())
D=load(C/'definition.json')
def verify():
 before=load(C/'sha256-before.json');after={p:sha(p) for p in before};result=dict(passed=before==after,files=len(before),changed=[p for p in before if before[p]!=after[p]],after=after);return result
class Monitor:
 def __init__(self,scratch):self.scratch=scratch;self.peak_bytes=0;self.peak_rss=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def sample(self):
  self.peak_bytes=max(self.peak_bytes,tree_bytes(self.scratch));rss=0
  for proc in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:rss+=proc.memory_info().rss
   except psutil.Error:pass
  self.peak_rss=max(self.peak_rss,rss)
 def run(self):
  while not self.stop.wait(.5):self.sample()
 def close(self):self.sample();self.stop.set();self.thread.join()
class Task:
 def __init__(self,index,pilot=False):
  self.model=D['models'][index];self.index=index;self.pilot=pilot;self.dest=E/('pilot' if pilot else self.model['name']);self.dest.mkdir(exist_ok=False);self.started=time.time();self.runs=[];self.timings=[]
  reserve=8*2**30 if pilot else load(C/'formal-resources.json')[self.model['name']]['scratch_reserve_bytes'];self.reservation=Reservation(reserve,self.dest)
  self.scratch=Path(tempfile.mkdtemp(prefix='bs4-fix-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));self.reservation.start(self.scratch);self.monitor=Monitor(self.scratch)
  self.runtime=self.scratch/'model';self.runtime.mkdir();mp=Path(self.model['model_path'])
  for n in ['train.toml','variables.json']:shutil.copy2(mp/n,self.runtime/n)
  for k in ['params','states']:
   p=mp/k/'best.pytree'/f'epoch_{self.model["checkpoint_epoch"]}';shutil.copytree(p,self.runtime/k/'best.pytree'/p.name)
  self.count=0
 def infer(self,tag,source,indices,ids,bs,mode='normal',reference=None):
  self.count+=1;d=self.scratch/f'{self.count:03}-{tag}';d.mkdir();graph=d/'inputs/graph'/f'{tag}.infer-HwithM.memory.npz'
  records=[dict(state_id=sid,source_id=sid,source_index=i) for sid,i in zip(ids,indices)];merge_graph(graph,[(Path(source),list(zip(indices,records)))])
  cfg=tomllib.loads(Path(self.model['jobs'][str(bs)]['config']).read_text());cfg['system'].update(device='cpu',float_type='fp64');cfg['model']['model_dir']=str(self.runtime);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag;cfg['data']['dataloader']=dict(self.model['train_loader'],batch_size=bs)
  (d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));batches=[list(range(i,min(i+bs,len(ids)))) for i in range(0,len(ids),bs)];assert all(len(b)==bs for b in batches)
  save(d/'options.json',dict(mode=mode,ids=ids,batches=batches,reference=reference or {}))
  env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':os.environ['SLURM_CPUS_PER_TASK'],'TMPDIR':str(self.scratch),'XDG_CACHE_HOME':str(self.scratch/'cache'),'MPLCONFIGDIR':str(self.scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(self.scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(2*2**30),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code')}
  begin=time.time()
  with (d/'inference.log').open('w') as f:ret=subprocess.run([PY,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT)
  self.monitor.sample()
  log=self.dest/(tag+'-inference.log');shutil.copy2(d/'inference.log',log)
  if ret.returncode:raise RuntimeError(f'{tag}: inference failed ({ret.returncode}), {log}')
  runtime=load(d/'runtime.json');assert runtime['success'] and runtime['x64'] and all('cpu' in x.lower() for x in runtime['devices'])
  files={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(files)==set(ids),(files.keys(),ids)
  calls=load(d/'actual-batches.json');assert [sid for b in calls for sid in b['structure_ids']]==ids;assert all(len(b['structure_ids'])==bs for b in calls)
  receipt=dict(tag=tag,runtime=runtime,config=cfg,batches=calls,inventory=load(d/'inventory.json'),raw=[dict(id=s,bytes=p.stat().st_size,sha256=sha(p)) for s,p in files.items()],elapsed_seconds=time.time()-begin);save(self.dest/(tag+'-receipt.json'),receipt);self.runs.append(receipt);self.timings.append(dict(tag=tag,seconds=receipt['elapsed_seconds'],structures=len(ids),batches=len(batches)))
  rows=[];vectors={}
  with zipfile.ZipFile(graph) as z:
   mapping=npy(z,'__info__:elements_orbital_map.npy').item();common=int(npy(z,'__info__:common_orbital_num.npy'))
   for i,sid in enumerate(ids):
    keys=npy(z,f'{i}:edge_key.npy');shape=npy(z,f'{i}:shape_mask.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in npy(z,f'{i}:x.npy')]);valid=[v.real.astype(bool) for v in decode_graph_labels((shape&npy(z,f'{i}:mask.npy')).astype(complex),shape,keys,counts,common)];labels=decode_graph_labels(npy(z,f'{i}:label.npy'),shape,keys,counts,common);pred=read_hdf5_blocks(files[sid],keys,counts);vectors[sid]=np.concatenate([p[v] for p,v in zip(pred,valid)]);assert vectors[sid].dtype==np.complex128;assert np.isfinite(vectors[sid]).all();row=dict(structure_id=sid)
    for typ in ['all','onsite','hopping']:
     errors=np.concatenate([abs(p-l)[v] for p,l,v,k in zip(pred,labels,valid,keys) if typ=='all' or bool(np.all(k[:3]==0) and k[3]==k[4])==(typ=='onsite')]);row[typ+'_MAE_u_eV']=float(errors.mean()*1e6);row[typ+'_elements']=len(errors)
    rows.append(row)
  # Exactly one source structure may have raw audit data, batch-4 / 84_4 only.
  if self.pilot and tag=='duplicate-84_4':
   audit=E/'audit/84_4';audit.mkdir(parents=True,exist_ok=True);p=files[ids[0]];shutil.copy2(p,audit/'hamiltonian_pred.h5');save(audit/'receipt.json',dict(source_structure='84_4',algorithm='four-identical',raw_sha256=sha(p),job_id=os.environ['SLURM_JOB_ID']))
  self.monitor.sample();assert d.parent==self.scratch;shutil.rmtree(d);print('DONE',tag,receipt['elapsed_seconds'],flush=True);return rows,vectors,calls,receipt
 def close(self,status,error=None):
  self.monitor.close();self.reservation.peak=max(self.reservation.peak,self.monitor.peak_bytes);self.reservation.close();verification=verify();save(self.dest/'completion.json',dict(status=status,error=error,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-self.started,peak_scratch_bytes=self.monitor.peak_bytes,peak_rss_bytes=self.monitor.peak_rss,timings=self.timings,sha256=verification,scratch=str(self.scratch)));assert verification['passed'];assert self.scratch.name.startswith('bs4-fix-');shutil.rmtree(self.scratch)
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def check(t):
 model=t.model;profile=model['jobs']['4']['profile'];graph=profile['graph'];source=D['source_graph'];sids=[r['state_id'] for r in profile['records'][:2]];cases=[(sid,graph,i) for i,sid in enumerate(sids)]
 if model['name']=='batch-4':cases.append(('84_4',source,D['selected']['84_4']))
 checks=dict(model=model['name'],passed=False,structures=[]);save(t.dest/'checks.json',checks)
 for sid,g,i in cases:
  base,b,_,receipt=t.infer('single-'+sid,g,[i],[sid],1);identity,v,_,_=t.infer('identity-'+sid,g,[i],[sid],1,'identity');identity_rel=rel(v[sid],b[sid]);row=dict(structure_id=sid,identity_relative_difference=identity_rel,identity_passed=identity_rel<=1e-12);checks['structures'].append(row);checks['inventory']=receipt['inventory'];save(t.dest/'checks.json',checks);assert row['identity_passed'],row
  ids=[f'pos{k:02}__{sid}' for k in range(4)];duplicate,v,calls,_=t.infer('duplicate-'+sid,g,[i]*4,ids,4,'observe');assert len(calls)==1
  reference={l['path']:{s:dict(Qpad_ref=v['Qpad']) for s,v in l['sectors'].items()} for l in calls[0]['layers']};_,corrected,_,_=t.infer('equivalent-'+sid,g,[i],[sid],1,'duplicate',reference)
  row.update(duplicate_equivalence_relative_difference=rel(corrected[sid],v[ids[0]]),duplicate_max_relative_difference=max(rel(v[s],v[ids[0]]) for s in ids),duplicate_MAE_eV=duplicate[0]['all_MAE_u_eV']/1e6,duplicate_Qpad=reference);row['equivalence_passed']=row['duplicate_equivalence_relative_difference']<=1e-10 and row['duplicate_max_relative_difference']<=1e-10;save(t.dest/'checks.json',checks);assert row['equivalence_passed'],row
  if sid=='84_4':
   row['T1_relative_error']=abs(row['duplicate_MAE_eV']/D['rules']['T1_expected_eV']-1);row['T1_passed']=row['T1_relative_error']<=1e-8;save(t.dest/'checks.json',checks);assert row['T1_passed'],row
 checks['passed']=True;save(t.dest/'checks.json',checks);return checks

def pilot():
 t=Task(0,True)
 try:check(t);t.close('passed');save(E/'checks.json',dict(status='pilot_passed',models={'batch-4':load(t.dest/'checks.json')}))
 except Exception as e:
  traceback.print_exc();t.close('stopped_check_failure',repr(e));save(E/'checks.json',dict(status='stopped_check_failure',models={'batch-4':load(t.dest/'checks.json')}));save(E/'completion.json',load(t.dest/'completion.json'));report=(E/'report.md').read_text();report=report.replace('结论：检查尚未完成，目前不能判断修正后能否单独用。','结论：第 1 步检查未通过，按要求停止；目前不能认定修正后可以单独用。');report+='\n停止原因：'+repr(e)+'\n\n试点收据：pilot/completion.json；详细检查：checks.json。未运行校准及全量 test。\n';(E/'report.md').write_text(report);raise
def csvout(p,rows):
 with Path(p).open('w',newline='') as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def formal(index):
 t=Task(index);checks=None
 try:
  if index==0:
   checks=load(E/'pilot/checks.json');assert checks['passed'];save(t.dest/'checks.json',checks)
  else:checks=check(t)
  save(t.dest/'checks-passed.json',dict(passed=True,job_id=os.environ['SLURM_JOB_ID']))
  while True:
   failures=[q for q in E.glob('*/check-failed.json')]
   if failures:raise RuntimeError('Global check gate stopped: '+str(failures))
   if all((E/m['name']/'checks-passed.json').exists() for m in D['models']):break
   time.sleep(15)
  m=t.model
  with zipfile.ZipFile(D['source_graph']) as z:sourceids=list(map(str,npy(z,'__info__:all_structure_id.npy')))
  ids=m['validation_ids'];assert set(ids).isdisjoint({r['source_id'] for r in m['jobs']['4']['profile']['records']});indices=[sourceids.index(s) for s in ids];_,v,calls,_=t.infer('calibration',D['source_graph'],indices,ids,4,'observe');del v
  assert len(calls)==16;reference={};fluctuations={}
  for path in [l['path'] for l in calls[0]['layers']]:
   reference[path]={};fluctuations[path]={}
   for sec in 'EO':
    layers=[next(l for l in c['layers'] if l['path']==path)['sectors'][sec] for c in calls]
    pad=np.array([l['Qpad'] for l in layers]);bar=np.array([l['Qreal']/4 for l in layers]);reference[path][sec]=dict(Qpad_ref=float(pad.mean()),Qbar_ref=float(bar.mean()));fluctuations[path][sec]={}
    for key,values in [('Qpad_ref',pad),('Qbar_ref',bar)]:
     mean=float(values.mean());fluctuations[path][sec][key]=dict(mean=mean,min=float(values.min()),max=float(values.max()),relative_std=float(values.std()/mean) if mean else 0.,relative_range=float(np.ptp(values)/mean) if mean else 0.,groups=values.tolist())
  save(t.dest/'calibration.json',dict(reference=reference,fluctuations=fluctuations,groups=[c['structure_ids'] for c in calls]));batchdoc=dict(calibration=[c['structure_ids'] for c in calls]);profile=m['jobs']['4']['profile'];testids=[r['state_id'] for r in profile['records']];allrows=[];baseline=None
  for algorithm in ['a','a2','b','c1','c2']:
   order=list(range(196));bs=4 if algorithm in ['a','a2'] else 1
   if algorithm=='a2':order=order[2:]+order[:2]
   ids=[testids[i] for i in order];mode=algorithm if algorithm in ['c1','c2'] else 'normal';rows,v,calls,_=t.infer(algorithm,profile['graph'],order,ids,bs,mode,reference)
   if algorithm=='a':baseline=v
   if algorithm in ['a','a2']:batchdoc[algorithm]=[c['structure_ids'] for c in calls]
   for row in rows:
    sid=row['structure_id'];row.update(model=m['name'],algorithm=algorithm,relative_to_a=rel(v[sid],baseline[sid]));allrows.append(row)
   if algorithm!='a':del v
   csvout(t.dest/'per-structure.csv',allrows);save(t.dest/'batches.json',batchdoc)
  del baseline;t.close('complete')
 except Exception as e:
  traceback.print_exc();save(t.dest/'check-failed.json',dict(error=repr(e)));t.close('stopped_check_failure' if not checks else 'failed',repr(e));raise

def submit_formal():
 p=load(E/'pilot/completion.json');assert p['status']=='passed';assert load(E/'pilot/checks.json')['passed'];resources={};ids=[]
 import re
 pilot_receipts=[load(q) for q in (E/'pilot').glob('*-receipt.json')]
 step_samples=[float(v) for q in (E/'pilot').glob('*-inference.log') for v in re.findall(r'([0-9.]+)s/step',q.read_text())];assert step_samples
 worst_batch_seconds=max(step_samples);worst_setup_seconds=max(r['runtime']['seconds'] for r in pilot_receipts)-min(step_samples)
 basebytes=sum(Path(q).stat().st_size for q in load(C/'sha256-before.json') if '/checkpoints/CrI3/batch-4/model/' in q)
 for i,m in enumerate(D['models']):
  modelbytes=sum(Path(q).stat().st_size for q in load(C/'sha256-before.json') if str(Path(m['model_path']))+'/' in q);ratio=max(1.,modelbytes/basebytes)
  graphbytes=Path(m['jobs']['4']['profile']['graph']).stat().st_size
  # Bound linear graph/retained-vector growth explicitly, then add the requested 50% margin.
  memory=math.ceil((p['peak_rss_bytes']*ratio+3*graphbytes)*1.5/2**20)
  scratch=math.ceil((p['peak_scratch_bytes']*ratio+3*graphbytes)*1.5)
  inference_runs=5+1+(0 if i==0 else 8);batch_count=49*2+196*3+16+(0 if i==0 else 8);seconds=math.ceil((inference_runs*worst_setup_seconds+batch_count*worst_batch_seconds)*ratio*1.5)
  resource=dict(cpus=12,memory_MiB=memory,time_seconds=seconds,scratch_reserve_bytes=scratch,model_bytes_ratio=ratio,pilot_worst_batch_seconds=worst_batch_seconds,pilot_worst_setup_seconds=worst_setup_seconds,extrapolated_batch_count=batch_count,extrapolated_inference_runs=inference_runs,extrapolation='pilot peak * model checkpoint size ratio + 3 * 196-structure graph bytes; then x1.5. Time: pilot maximum observed setup + first-batch seconds from official progress log, extrapolated to actual inference runs and batch counts (conservatively charging compilation to every batch), * model ratio *1.5. CPU: pilot 8 x1.5.');resources[m['name']]=resource
 save(C/'formal-resources.json',resources)
 for i,m in enumerate(D['models']):
  resource=resources[m['name']];script=C/(m['name']+'.sbatch');script.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1\nexport OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"\ncd '+str(R)+'\nexec '+PY+' -B '+str(C/'workflow.py')+' formal '+str(i)+'\n')
  args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=12',f"--mem={resource['memory_MiB']}M",f"--time={math.ceil(resource['time_seconds']/60)}",'--job-name=bs4-fix-'+m['name'],f"--output={C}/formal-{m['name']}-%j.out",f"--error={C}/formal-{m['name']}-%j.err",str(script)]
  job=subprocess.check_output(args,text=True).strip().split(';')[0];ids.append(dict(model=m['name'],job_id=job));save(C/'formal-submission.json',ids)
 script=C/'aggregate.sbatch';script.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\ncd '+str(R)+'\nexec '+PY+' -B '+str(C/'aggregate.py')+'\n')
 agg=subprocess.check_output(['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=1','--mem=2G','--time=00:30:00','--dependency=afterany:'+':'.join(x['job_id'] for x in ids),'--job-name=bs4-fix-aggregate',f'--output={C}/aggregate-%j.out',f'--error={C}/aggregate-%j.err',str(script)],text=True).strip().split(';')[0]
 save(C/'aggregate-submission.json',dict(job_id=agg,depends_on=ids));save(E/'completion.json',dict(status='formal_submitted',pilot=load(E/'pilot/completion.json'),formal=ids,aggregation_job_id=agg))
 print('FORMAL_SUBMITTED',ids,'AGGREGATE',agg,flush=True)

if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID'),'Numerical work requires CPU Slurm'
 assert socket.gethostname()!='qdd10nb24a01g1'
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='formal':formal(int(sys.argv[2]))
 elif sys.argv[1]=='submit-formal':submit_formal()
