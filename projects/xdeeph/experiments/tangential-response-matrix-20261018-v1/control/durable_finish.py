"""Durable Slurm supervisor. Existing interactive orchestration has first priority.
Never duplicate running inference jobs; no modification of other jobs.
"""
import os,sys,json,time,subprocess,traceback
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
if (C/'parallel-execution-amendment.json').exists():
 import runpy
 runpy.run_path(str(C/'parallel_dispatch.py'),run_name='__main__')
 sys.exit(0)
sys.path.insert(0,str(C))
# Load orchestration helpers without executing its already-started top-level run.
exec(compile((C/'orchestrate.py').read_text().split('repro=[')[0],str(C/'orchestrate.py'),'exec'))
def update(**kw):
 p=E/'completion.json';v=load(p) if p.exists() else {};v.update(kw);save(p,v)
def await_existing(p,seconds=180):
 for _ in range(seconds//10):
  if p.exists():return True
  time.sleep(10)
 return p.exists()
try:
 assert load(C/'reproduction-gate.json')['passed']
 wait(load(C/'pilot-submission.json'))
 gatepath=C/'pilot-gate.json';fullpath=C/'full-submission.json'
 if not await_existing(gatepath):
  gate=dict(passed=True,k={},resources=[])
  for mi in [0,8]:
   r=root(mi,0,'pilot');v=[load(r/n/'result-final.json') for n in ['DFT','model']];assert all(a['passed'] for a in v);assert all(load(r/n/'k-check.json')['passed'] for n in ['DFT','model']);gate['k'][MS[mi]['material']]=max(a['k'] for a in v);gate['resources'].append(load(r/'resources.json'))
  save(gatepath,gate)
 assert load(gatepath)['passed']
 if not await_existing(fullpath):
  jobs=[]
  for mi in range(10):
   for si in range(4):
    if mi in [0,8] and si==0:continue
    jobs.append(submit(mi,si,'full'));save(C/'durable-full-submission-progress.json',jobs)
  save(fullpath,jobs)
 jobs=load(fullpath);assert len(jobs)==38
 update(done=False,status='full_running',full_submitted=True,full_jobs=jobs,pilot_passed=True)
 wait(jobs)
 # Give the original controller time to finalize; otherwise do it here.
 complete=False
 for _ in range(90):
  if load(E/'completion.json').get('done'):complete=True;break
  if (C/'orchestration-error.json').exists():break
  time.sleep(10)
 if not complete:
  subprocess.run([sys.executable,'-B',str(C/'export_bonds.py')],check=True)
  subprocess.run([sys.executable,'-B',str(C/'aggregate.py')],check=True)
 assert load(E/'completion.json')['done']
 import hashlib
 for manifest in ['analysis-code-before.json','durable-code-before.json','predeclared-clarification-sha256.json']:
  original=load(C/manifest)
  actual={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in original}
  assert original==actual,('implementation changed',manifest)
  save(C/manifest.replace('before','after').replace('sha256.json','sha256-after.json'),dict(all_unchanged=True,files=actual))
 save(C/'durable-finish.json',dict(done=True,job_id=os.environ.get('SLURM_JOB_ID'),report=str(E/'report.md')))
except BaseException as exc:
 update(done=False,status='incomplete',durable_supervisor_error=repr(exc),report_final=False)
 save(C/'durable-error.json',dict(error=repr(exc),traceback=traceback.format_exc()))
 raise
