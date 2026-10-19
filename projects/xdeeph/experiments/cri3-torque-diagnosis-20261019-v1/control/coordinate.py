"""Durable CPU coordinator. Completeness is determined by receipts, never queue disappearance."""
import os,json,time,subprocess,traceback,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph/bin/python'
def load(q):return json.loads(q.read_text())
def save(q,v):
 t=q.with_suffix(q.suffix+'.new');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(q)
ms=load(E.parent/'tangential-response-matrix-20261018-v1/control/models.json');ms=[m for m in ms if m['material']=='CrI3' or m['id']=='NiBr2-G96-long'];sel=load(E.parent/'tangential-response-matrix-20261018-v1/control/selection.json')
def root(mi,si):return E/'tasks'/ms[mi]['id']/sel[ms[mi]['material']]['selected'][si]['id']
def wait(jobs):
 pending=jobs.copy()
 while pending:
  active=set(subprocess.check_output(['squeue','-h','-j',','.join(v['job_id'] for v in pending),'-o','%i'],text=True).split())
  for j in pending[:]:
   q=root(j['modelindex'],j['structureindex'])/'completion.json'
   if q.exists():assert load(q)['done'];pending.remove(j)
   elif j['job_id'] not in active:raise RuntimeError('Job exited without completion '+str(j))
  if pending:time.sleep(20)
try:
 save(E/'completion.json',dict(done=False,status='pilot_running',pilot_job='30115',A='completed',report_final=False))
 wait([dict(job_id='30115',modelindex=3,structureindex=0)])
 assert load(C/'pilot-gate.json')['passed'];assert load(root(3,0)/'resources.json')['passed']
 jobs=[]
 for mi,m in enumerate(ms):
  for si in range(4):
   if (mi,si)==(3,0):continue
   cmd=['sbatch','--parsable','--job-name=torque-diag-'+str(mi)+'-'+str(si),'--cpus-per-task=32','--mem=64G','--time=720','--exclude=qdd10nb24a01g1','--output='+str(E/'logs/task-%j.out'),'--error='+str(E/'logs/task-%j.err'),str(C/'task.sbatch'),str(mi),str(si),'full']
   jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(dict(job_id=jid,modelindex=mi,structureindex=si));save(C/'full-submission.json',jobs)
 save(E/'completion.json',dict(done=False,status='full_running',pilot_passed=True,jobs=jobs,A='completed',report_final=False));wait(jobs)
 subprocess.run([PY,'-B',str(C/'analyze.py'),'final'],check=True)
 assert load(E/'completion.json')['done'];save(C/'coordinator-finish.json',dict(done=True,job_id=os.environ['SLURM_JOB_ID']))
except BaseException as exc:
 save(E/'completion.json',dict(done=False,status='incomplete',error=repr(exc),report_final=False));save(C/'coordinator-error.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
