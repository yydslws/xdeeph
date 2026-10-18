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
 for mi in [0,8]:
  for si in [0,1]:
   m=MS[mi];sid=SEL[m['material']]['selected'][si]['id'];root=root_for('pilot',m['id'],sid)
   entry={name:json.loads((root/(name+'.json')).read_text()) for name in ['zero-check','k-check','completion','resources']};globalroot=E/'pilot-global'/m['id']/sid
   if globalroot.exists():
    assert json.loads((globalroot/'completion.json').read_text())['done'];globalcheck=json.loads((globalroot/'k-check.json').read_text());entry['k-check']['passed']=all(r['passed'] for r in entry['k-check']['rows'] if r['kind']=='pair_K') and globalcheck['passed'];entry['corrected_global_check']=globalcheck
   records.append(dict(model=m['id'],structure=sid,**entry));resources.append(entry['resources'])
 passed=all(r['zero-check']['passed'] and r['k-check']['passed'] and r['completion']['done'] for r in records);save(C/'pilot-gate.json',dict(passed=passed,pilots=records));return passed,resources

def launch():
 ok,resources=gate()
 if not ok:finish('stopped_pilot_numerical_gate');return []
 path=C/'production-submission.json'
 if path.exists():return json.loads(path.read_text())['all_jobs']
 assert sum(q.stat().st_size for q in E.rglob('*') if q.is_file())<10*2**30
 memory=max(12000,math.ceil(max(r['peak_RSS_bytes'] for r in resources)*1.5/2**20));minutes=max(60,math.ceil(max(r['elapsed_seconds'] for r in resources)*1.5/60));jobs=[];local=[];pairjobs=[]
 plan=dict(submitted=False,local=[],pairs=[],all_jobs=[],resource_margin=1.5,pilot_peak_RSS_bytes=max(r['peak_RSS_bytes'] for r in resources),pilot_max_seconds=max(r['elapsed_seconds'] for r in resources))
 save(C/'implementation-sha256-before.json',{str(q):sha(q) for q in C.glob('*.py')});save(path,plan)
 for mi,m in enumerate(MS):
  for si in range(4):
   if mi in [0,8] and si<2:continue
   jid=submit(['--cpus-per-task=8','--mem='+str(memory)+'M','--time='+str(minutes)],f'fvf-full-{mi}-{si}','task.sbatch',[mi,si,'full']);local.append(jid);plan['local'].append(dict(job_id=jid,modelindex=mi,structureindex=si));plan['all_jobs'].append(jid);save(path,plan)
 plan.update(submitted=True,memory_MiB=memory,local_minutes=minutes,pair_minutes=720,local_cpus=8,pair_cpus=8,max_array_concurrency_per_model={'NiBr2':20,'CrI3':12});save(path,plan);return plan['all_jobs']

def launch_pairs():
 path=C/'production-submission.json';plan=json.loads(path.read_text())
 if plan['pairs']:return [r['array_job_id'] for r in plan['pairs']]
 for mi,m in enumerate(MS):
  for si,s in enumerate(SEL[m['material']]['selected']):
   phase='pilot' if mi in [0,8] and si<2 else 'full';root=root_for(phase,m['id'],s['id']);assert json.loads((root/'completion.json').read_text())['done'];assert json.loads((root/'run/receipt.json').read_text())['scratch_deleted']
 endpoint_jobs=sum(500 if m['material']=='NiBr2' else 980 for m in MS);current=sum(q.stat().st_size for q in E.rglob('*') if q.is_file());bound=current+endpoint_jobs*2**20
 assert bound<10*2**30,('Conservative persistent statistics budget exceeds 10GiB',bound)
 save(C/'storage-plan.json',dict(current_bytes=current,endpoint_jobs=endpoint_jobs,conservative_metadata_bytes_per_endpoint=2**20,projected_upper_bytes=bound,limit_bytes=10*2**30,raw_H_and_graphs='node local only, no persistent raw fallback'))
 for mi,m in enumerate(MS):
  n=500 if m['material']=='NiBr2' else 980
  jid=submit(['--cpus-per-task=8','--mem='+str(plan['memory_MiB'])+'M','--time=720','--array=0-'+str(n-1)+'%'+str(20 if m['material']=='NiBr2' else 12)],f'fvf-pairs-{mi}','pairs.sbatch',[mi]);plan['pairs'].append(dict(array_job_id=jid,modelindex=mi,endpoints=n,all_unordered_pairs=True));plan['all_jobs'].append(jid);save(path,plan)
 return [r['array_job_id'] for r in plan['pairs']]

def active(jobs):
 if not jobs:return False
 cmd=['squeue','--noheader','--jobs='+','.join(jobs),'--format=%i %T'];r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);return bool(r.stdout.strip())

def main():
 recover_if_needed()
 correct_pilot_globals()
 jobs=launch()
 if not jobs:return
 finish('production_running')
 while active(jobs):
  save(C/'execution-status.json',dict(state='production_running',checked_unix=time.time(),jobs=jobs));time.sleep(60)
 jobs=launch_pairs()
 finish('DFT_pairs_running')
 while active(jobs):
  save(C/'execution-status.json',dict(state='DFT_pairs_running',checked_unix=time.time(),jobs=jobs));time.sleep(60)
 finish('incomplete_production')
 if not json.loads((E/'completion.json').read_text())['scientific_complete']:raise RuntimeError('Jobs no longer active but required artifacts/checks incomplete; see report and task logs')
 impl=json.loads((C/'implementation-sha256-before.json').read_text());save(C/'implementation-sha256-after.json',dict(all_unchanged=all(sha(q)==h for q,h in impl.items()),files={q:sha(q) for q in impl}))
 save(C/'execution-status.json',dict(state='scientific_complete_with_execution_deviation' if (C/'import-side-effect-incident.json').exists() else 'complete',checked_unix=time.time()))

if __name__=='__main__':
 try:main()
 except Exception:
  save(C/'coordinator-error.json',dict(traceback=traceback.format_exc()));finish('incomplete_execution_error');raise
