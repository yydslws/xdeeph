import sys,json,subprocess,fcntl,hashlib
from pathlib import Path
import ensemble as e
import importlib.util
_spec=importlib.util.spec_from_file_location('ensemble_submission_original',Path(__file__).with_name('submit.py'))
original=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(original)
C,D,R=e.C,e.D,e.R
NODES=['qdd10nb24a02g1','qdd10nb24a03g1','qdd10nb24a04g1','qdd10nb24a09g1']

def layout():
 probes={n:e.js(C/('parallel-probe-'+n+'.json')) for n in NODES}
 cpu=e.js(C/'parallel-probe-qdd10nb24a10g1.json')['cpu_model']
 for n,p in probes.items():assert p['local_ok'] and p['slots']>=4 and p['cpu_model']==cpu,(n,p)
 result=dict(nodes={n:dict(slots=4,ready_slots=2,dependent_slots=2,free_GiB=probes[n]['free_bytes']/2**30) for n in NODES},max_simultaneous=16,max_ready_before_training_completion=8,wide_local_peak_GiB=18,mechanism_local_peak_GiB=20,slot_reservation_GiB=22,headroom_GiB=4,storage_mode='stats-only',cpu_model=cpu,excluded_nodes={'qdd10nb24a01g1':'share mount/environment unavailable','qdd10nb24a10g1':'limited local disk; leave original training/wide chain on this node'})
 e.save(C/'parallel-layout.json',result);return result

def tasks():
 co=e.js(C/'plan.json');ready=[];dependent=[];estimated=[]
 # Mechanism jobs first: use nodes02/03 independently from wide DTR, no serial wait for120 structures.
 for i in [0,1]:ready.append(dict(id=co[i]['id'],combo=i,sid='all300',mode='mechanism'))
 for i,q in enumerate(co):
  for sid in q['structures']:
   t=dict(id=q['id'],combo=i,sid=sid,mode='wide',dependency=q['training_dependency']);(dependent if q['training_dependency'] else ready).append(t);estimated.append(t)
  if q['material']=='NiBr2':
   estimated += [dict(id=q['id']+'-mechanism',combo=i,sid=str(s),mode='mechanism-estimate',dependency=None) for s in range(300)]
 return ready,dependent,[dict(t,id=t['id']+'-'+str(k)) for t in estimated for k in range(4)]

def training_dependency():
 probe=subprocess.run(['scontrol','show','job','18235'],text=True,capture_output=True);desc=probe.stdout+probe.stderr;(C/'parallel-training-dependency.txt').write_text(desc)
 start=(C/'dependency-18235-start.txt').read_text();assert 'bsfresh-CrI3-B16-long-seed44' in start and 'DependencyNeverSatisfied' not in start
 if probe.returncode==0 and 'JobState=COMPLETED' not in desc:
  assert 'bsfresh-CrI3-B16-long-seed44' in desc and 'DependencyNeverSatisfied' not in desc and any('JobState='+s in desc for s in ['RUNNING','PENDING','COMPLETING'])
  return 'afterok:18235'
 training=e.js(R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/effective-training-submission.json')
 for co in e.js(C/'plan.json'):
  if not co['training_dependency']:continue
  for m in co['models']:
   if 'training_directory' not in m:continue
   td=Path(m['training_directory']);assert e.js(td/'completion.json')['done'];source,epoch=e.resolve(m);rec=next(q for q in training if q['name']==m['id']);text=(source.parent/'deepx.log').read_text();assert f"Epoch {rec['expected_final_epoch']} |" in text and 'Use-Best-Epoch' in text
 e.save(C/'parallel-training-completed.json',dict(done=True,original_training_job='18235',verification='current fresh training completion receipts, best metadata, final epoch logs'))
 return None

def submit_batch(node,tasks,name,dep,slots):
 filename=name+'-'+node+'-tasks.json';e.save(C/filename,tasks)
 cmd=['sbatch','--parsable','--partition=gpu','--nodelist='+node,'--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=32G','--time=08:00:00','--chdir='+str(R),'--job-name=ensemble-'+name,'--array=0-'+str(len(tasks)-1)+'%'+str(slots),'--output='+str(C/'%x-%A_%a.out'),'--error='+str(C/'%x-%A_%a.err')]
 if dep:cmd.append('--dependency='+dep)
 cmd += [str(C/'run-parallel.sh'),filename];job=subprocess.check_output(cmd,text=True).strip()
 return dict(job_id=job,node=node,group=name,tasks=len(tasks),concurrency=slots,dependency=dep,command=cmd)

def full():
 with (C/'parallel-submit.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (C/'full-submission.json').exists():raise RuntimeError('Full jobs already submitted; refusing duplicates')
  co=e.js(C/'plan.json')
  for t in e.js(C/'pilot-tasks.json'):
   p=e.js(D/'pilot'/co[t['combo']]['id']/t['sid']/'pilot-pass.json');assert p['done'] and p['all_fields_equal'] and p['max_linearity_abs_error']<=1e-12
  config=layout();ready,dependent,est=tasks();estimate=original.gate(est,'full-estimate.json');estimate['local_concurrency_per_node']=4;e.save(C/'full-estimate.json',estimate);assert estimate['estimate_GiB']<=20
  dep=training_dependency();records=[]
  for j,node in enumerate(NODES):
   records.append(submit_batch(node,ready[j::len(NODES)],'ready-parallel',None,config['nodes'][node]['ready_slots']))
   # Independent branch: no dependency on ready DTR or mechanism arrays.
   records.append(submit_batch(node,dependent[j::len(NODES)],'dependent-parallel',dep,config['nodes'][node]['dependent_slots']))
  e.save(C/'full-submission.json',records);e.save(C/'parallel-full-submission.json',dict(jobs=records,layout=config,estimate_GiB=estimate['estimate_GiB']))
  report=original.sbatch(C/'report.sh',[],dep='afterany:'+':'.join(r['job_id'] for r in records),name='ensemble-report',hours='00:30:00');e.save(C/'report-submission.json',report)
  print('FULL_PARALLEL_SUBMITTED',json.dumps(records),flush=True)

if __name__=='__main__':
 if sys.argv[1]=='prepare':
  config=layout();ready,dependent,est=tasks();estimate=original.gate(est,'parallel-preview-estimate.json');e.save(C/'parallel-prepared.json',dict(ready_tasks=len(ready),dependent_tasks=len(dependent),layout=config,estimate_GiB=estimate['estimate_GiB'],pilot_gate_job='18761',pilot_array_job='18760',training_job='18235'));print(json.dumps(config),flush=True)
 else:full()
