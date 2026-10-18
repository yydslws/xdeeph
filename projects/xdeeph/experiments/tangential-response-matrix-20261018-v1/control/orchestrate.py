import json,subprocess,time,sys
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text())
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def root(mi,si,phase):return E/phase/MS[mi]['id']/SEL[MS[mi]['material']]['selected'][si]['id']
def submit(mi,si,phase):
 name=f'tangent-{phase}-{mi}-{si}';cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task=8','--mem=16G','--time=360','--exclude=qdd10nb24a01g1','--output='+str(E/'logs'/f'{phase}-%j.out'),'--error='+str(E/'logs'/f'{phase}-%j.err'),str(C/'task.sbatch'),str(mi),str(si),phase]
 jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];print(name,jid,flush=True);return dict(job_id=jid,modelindex=mi,structureindex=si,phase=phase)
def wait(jobs):
 pending=list(jobs)
 while pending:
  active=set(subprocess.check_output(['squeue','-h','-j',','.join(v['job_id'] for v in pending),'-o','%i'],text=True).split())
  for j in pending[:]:
   rp=root(j['modelindex'],j['structureindex'],j['phase'])
   if (rp/'completion.json').exists():
    assert load(rp/'completion.json')['done'];print('complete',j,flush=True);pending.remove(j)
   elif j['job_id'] not in active:raise RuntimeError('Job exited without completion: '+str(j))
  if pending:time.sleep(20)
repro=[dict(**v,modelindex=0,structureindex=v['structure_index'],phase='reproduction') for v in load(C/'reproduction-submission.json')]
try:
 wait(repro);checks=[]
 for si in range(4):
  for name in ['DFT','model']:
   v=load(root(0,si,'reproduction')/name/'result.json');assert v['passed'];checks.append(v['relative_reproduction_error'])
 save(C/'reproduction-gate.json',dict(passed=True,max_relative_error=max(checks),checks=checks));print('REPRODUCTION PASSED',max(checks),flush=True)
 jobs=[submit(mi,0,'pilot') for mi in [0,8]];save(C/'pilot-submission.json',jobs);wait(jobs)
 gate=dict(passed=True,k={},resources=[])
 for mi in [0,8]:
  r=root(mi,0,'pilot');v=[load(r/n/'result-final.json') for n in ['DFT','model']];assert all(a['passed'] for a in v);gate['k'][MS[mi]['material']]=max(a['k'] for a in v);gate['resources'].append(load(r/'resources.json'))
 save(C/'pilot-gate.json',gate);print('PILOT PASSED',gate,flush=True)
 jobs=[submit(mi,si,'full') for mi in range(10) for si in range(4) if not (mi in [0,8] and si==0)];save(C/'full-submission.json',jobs);wait(jobs)
 subprocess.run([sys.executable,'-B',str(C/'aggregate.py')],check=True);print('EXPERIMENT COMPLETED',flush=True)
except BaseException as exc:
 save(C/'orchestration-error.json',dict(error=repr(exc)));print('STOPPED',repr(exc),flush=True);raise
