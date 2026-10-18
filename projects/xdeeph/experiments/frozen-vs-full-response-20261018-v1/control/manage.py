"""Artifact-gated execution; submissions are never treated as completions."""
from response_core import *
import subprocess,math,traceback
from fvf_finalize import finish
from pilot_recovery import recover_if_needed,root_for,correct_pilot_globals

def submit(args,name,script,extra=(),dependency=None):
 cmd=['sbatch','--parsable','--job-name='+name,'--exclude=qdd10nb24a01g1','--output='+str(E/'logs'/(name+'-%j.out')),'--error='+str(E/'logs'/(name+'-%j.err')),*args]
 if dependency:cmd+=['--dependency=afterok:'+':'.join(dependency)]
 cmd+=[str(C/script),*map(str,extra)];return subprocess.check_output(cmd,text=True).strip().split(';')[0]

def gate():
 resources=[];records=[]
 assert json.loads((E/'method-checks.json').read_text())['passed'];assert json.loads((E/'fit-method-checks.json').read_text())['passed'];assert json.loads((E/'aggregation-method-checks.json').read_text())['passed']
 assert json.loads((E/'sampled-design-checks.json').read_text())['passed']
 for mi in [0,8]:
  for si in [0,1]:
   m=MS[mi];sid=SEL[m['material']]['selected'][si]['id'];root=root_for('pilot',m['id'],sid)
   entry={name:json.loads((root/(name+'.json')).read_text()) for name in ['zero-check','k-check','completion','resources']};globalroot=E/'pilot-global'/m['id']/sid
   if globalroot.exists():
    assert json.loads((globalroot/'completion.json').read_text())['done'];globalcheck=json.loads((globalroot/'k-check.json').read_text());entry['k-check']['passed']=all(r['passed'] for r in entry['k-check']['rows'] if r['kind']=='pair_K') and globalcheck['passed'];entry['corrected_global_check']=globalcheck
   records.append(dict(model=m['id'],structure=sid,**entry));resources.append(entry['resources'])
 passed=all(r['zero-check']['passed'] and r['k-check']['passed'] and r['completion']['done'] for r in records);save(C/'pilot-gate.json',dict(passed=passed,pilots=records));return passed,resources

def launch():
 if (C/'immediate-queue-authorization.json').exists():
  resources=[json.loads(q.read_text()) for phase in ['pilot','pilot-global'] for q in (E/phase).glob('*/*/resources.json')]
  assert resources
 else:
  ok,resources=gate()
  if not ok:finish('stopped_pilot_numerical_gate');return []
 path=C/'production-immediate.json'
 if path.exists():return json.loads(path.read_text())['all_jobs']
 assert sum(q.stat().st_size for q in E.rglob('*') if q.is_file())<10*2**30
 memory=max(12000,math.ceil(max(r['peak_RSS_bytes'] for r in resources)*1.5/2**20));minutes=max(60,math.ceil(max(r['elapsed_seconds'] for r in resources)*1.5/60));jobs=[];local=[];pairjobs=[]
 plan=dict(submitted=False,local=[],pairs=[],all_jobs=[],resource_margin=1.5,pilot_peak_RSS_bytes=max(r['peak_RSS_bytes'] for r in resources),pilot_max_seconds=max(r['elapsed_seconds'] for r in resources))
 save(C/'implementation-sha256-before.json',{str(q):sha(q) for q in C.glob('*.py')});save(path,plan)
 for mi,m in enumerate(MS):
  for si in range(4):
   if mi in [0,8] and si<2:continue
   jid=submit(['--cpus-per-task=8','--mem='+str(memory)+'M','--time='+str(minutes)],f'fvf-full-{mi}-{si}','task.sbatch',[mi,si,'full']);local.append(jid);plan['local'].append(dict(job_id=jid,modelindex=mi,structureindex=si));plan['all_jobs'].append(jid);save(path,plan)
 plan.update(submitted=True,memory_MiB=memory,local_minutes=minutes,pair_minutes=720,local_cpus=8,max_array_concurrency_per_model={'NiBr2':48,'CrI3':32});save(path,plan);return plan['all_jobs']

def launch_pairs(stage=500,materials=None):
 from pair_sampling import PAIR_MODELS
 path=C/'production-immediate.json';plan=json.loads(path.read_text());materials=materials or ['NiBr2','CrI3']
 existing=[r['array_job_id'] for r in plan['pairs'] if r.get('stage')==stage and MS[r['modelindex']]['material'] in materials]
 if existing:return existing
 assert (C/'immediate-queue-authorization.json').exists() or json.loads((C/'pilot-gate.json').read_text())['passed']
 sampling=json.loads((C/'pair-sampling.json').read_text());current=sum(q.stat().st_size for q in E.rglob('*') if q.is_file());bound=current+sum(sampling['materials'][MS[mi]['material']]['stages'][str(st)]['tasks'] for mi in PAIR_MODELS for st in [500,2000])*2**20
 assert bound<10*2**30,('Persistent metadata budget exceeds 10GiB',bound)
 save(C/'storage-plan.json',dict(current_bytes=current,projected_upper_bytes=bound,limit_bytes=10*2**30,raw_H_and_graphs='node-local only',sampled=True))
 benchmark=json.loads((C/'parallel-benchmark.json').read_text());assert benchmark['passed'];resources={}
 for mat,pilotindex in [('NiBr2',0),('CrI3',8)]:
  samples=[json.loads((root_for('pilot',MS[pilotindex]['id'],st['id'])/'resources.json').read_text()) for st in SEL[mat]['selected'][:2]]
  mem=max(12000,math.ceil(max(r['peak_RSS_bytes'] for r in samples)*1.5/2**20));timings=[r for r in benchmark['rows'] if r['model']==MS[pilotindex]['id']];best=min(timings,key=lambda r:r['threads']*r['seconds_per_energy'])['threads'];resources[mat]=dict(cpus=max(best,math.ceil(mem/15500)),memory_MiB=mem)
 plan['pair_resources']=resources;save(path,plan);jobs=[]
 for mi in PAIR_MODELS:
  m=MS[mi];mat=m['material']
  if mat not in materials:continue
  n=sampling['materials'][mat]['stages'][str(stage)]['tasks']
  if not n:continue
  resource=resources[mat]
  jid=submit(['--cpus-per-task='+str(resource['cpus']),'--mem='+str(resource['memory_MiB'])+'M','--time=120','--array=0-'+str(n-1)+'%'+str(plan['max_array_concurrency_per_model'][mat])],f'fvf-sampled-{stage}-{mi}','sampled_pairs.sbatch',[mi,stage]);jobs.append(jid);plan['pairs'].append(dict(array_job_id=jid,modelindex=mi,stage=stage,endpoints=n,all_unordered_pairs=False,**resource));plan['all_jobs'].append(jid);save(path,plan)
 return jobs

def active(jobs):
 if not jobs:return False
 cmd=['squeue','--noheader','--jobs='+','.join(jobs),'--format=%i %T'];r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);return bool(r.stdout.strip())

def main():
 while (C/'amendment-in-progress.json').exists() and not json.loads((C/'amendment-in-progress.json').read_text()).get('ready'):time.sleep(10)
 if not (C/'immediate-queue-authorization.json').exists():
  recover_if_needed()
  correct_pilot_globals()
 jobs=launch()
 if not jobs:return
 pairjobs=launch_pairs(500);localjobs=jobs
 finish('local_and_sampled_500_running')
 while active(pairjobs):
  save(C/'execution-status.json',dict(state='local_and_sampled_500_running',checked_unix=time.time(),local_jobs=localjobs,pair_jobs=pairjobs));time.sleep(60)
 from sampled_pair_aggregate import decide
 decision=decide();expanded=[mat for mat,r in decision.items() if r['expand']];extra=launch_pairs(2000,expanded) if expanded else [];jobs=list(dict.fromkeys([*localjobs,*extra]))
 finish('local_and_adaptive_pairs_running')
 while active(jobs):
  save(C/'execution-status.json',dict(state='local_and_adaptive_pairs_running',checked_unix=time.time(),jobs=jobs,decision=decision));time.sleep(60)
 
 while (C/'immediate-queue-authorization.json').exists() and active(['27724']):
  save(C/'execution-status.json',dict(state='production_finished_waiting_pilot_validation',checked_unix=time.time()));time.sleep(60)
 finish('incomplete_production')
 if not json.loads((E/'completion.json').read_text())['scientific_complete']:raise RuntimeError('Jobs no longer active but required artifacts/checks incomplete; see report and task logs')
 impl=json.loads((C/'implementation-sha256-before.json').read_text());save(C/'implementation-sha256-after.json',dict(all_unchanged=all(sha(q)==h for q,h in impl.items()),files={q:sha(q) for q in impl}))
 save(C/'execution-status.json',dict(state='scientific_complete_with_execution_deviation' if (C/'import-side-effect-incident.json').exists() else 'complete',checked_unix=time.time()))

if __name__=='__main__':
 try:main()
 except Exception:
  save(C/'coordinator-error.json',dict(traceback=traceback.format_exc()));finish('incomplete_execution_error');raise
