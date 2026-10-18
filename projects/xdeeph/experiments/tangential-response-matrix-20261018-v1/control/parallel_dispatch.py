"""User-authorized parallel dispatch; pilot checks remain required for final validity."""
import json,os,sys,time,hashlib,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
exec(compile((C/'orchestrate.py').read_text().split('repro=[')[0],str(C/'orchestrate.py'),'exec'))
def update(**kw):
 v=load(E/'completion.json');v.update(kw);save(E/'completion.json',v)
if '--submit' in sys.argv:
 assert not (C/'full-submission.json').exists()
 assert load(C/'reproduction-gate.json')['passed']
 # Stop only this experiment's waiting Python dispatcher, not scientific jobs.
 pid=3994299
 args=Path(f'/proc/{pid}/cmdline').read_bytes()
 assert b'tangential-response-matrix-20261018-v1/control/orchestrate.py' in args
 os.kill(pid,15)
 save(C/'parallel-execution-amendment.json',dict(user_instruction='别试点了，直接同时进行跑',timestamp=time.strftime('%Y-%m-%dT%H:%M:%S%z'),waiting_controller_pid=pid,pilot_jobs_retained=True,numerical_settings_unchanged=True,k={'NiBr2':12,'CrI3':12},final_pilot_checks_required=True))
 save(C/'pilot-gate.json',dict(passed=False,validation_pending=True,k={'NiBr2':12,'CrI3':12},reason='User authorized full dispatch before pilot completes; this is not a validation pass.'))
 jobs=[]
 for mi in range(10):
  for si in range(4):
   if mi in [0,8] and si==0:continue
   jobs.append(submit(mi,si,'full'));save(C/'parallel-submission-progress.json',jobs)
 save(C/'full-submission.json',jobs)
 update(done=False,status='pilot_and_full_running',full_submitted=True,full_jobs=jobs,pilot_passed=False,execution_amendment='control/parallel-execution-amendment.json')
else:
 try:
  wait(load(C/'pilot-submission.json'))
  gate=dict(passed=True,k={},resources=[])
  for mi in [0,8]:
   r=root(mi,0,'pilot');v=[load(r/n/'result-final.json') for n in ['DFT','model']]
   assert all(a['passed'] and a['k']==12 for a in v)
   assert all(load(r/n/'k-check.json')['passed'] for n in ['DFT','model'])
   gate['k'][MS[mi]['material']]=12;gate['resources'].append(load(r/'resources.json'))
  save(C/'pilot-gate.json',gate)
  jobs=load(C/'full-submission.json');assert len(jobs)==38
  update(status='full_running',pilot_passed=True)
  wait(jobs)
  subprocess.run([sys.executable,'-B',str(C/'export_bonds.py')],check=True)
  subprocess.run([sys.executable,'-B',str(C/'aggregate.py')],check=True)
  assert load(E/'completion.json')['done']
  revisions=load(C/'parallel-code-revision.json')
  for manifest in ['analysis-code-before.json','durable-code-before.json','predeclared-clarification-sha256.json']:
   original=load(C/manifest);actual={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in original}
   expected=dict(original)
   for p,v in revisions['authorized_after'].items():
    if p in expected:expected[p]=v
   assert expected==actual,manifest
   save(C/(manifest+'.parallel-after.json'),dict(matches_authorized_revision=True,files=actual))
  for p,h in revisions['authorized_after'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
  with (E/'report.md').open('a') as f:f.write('\n执行顺序按用户后续指令调整为pilot与其余38项同时提交；未等待pilot才启动全量。数值设置及最终pilot收敛验收保持不变，见control/parallel-execution-amendment.json。\n')
  v=load(E/'completion.json');v['execution_amendment']='control/parallel-execution-amendment.json';save(E/'completion.json',v)
  save(C/'durable-finish.json',dict(done=True,job_id=os.environ.get('SLURM_JOB_ID'),parallel_dispatch=True))
 except BaseException as exc:
  import traceback
  update(done=False,status='incomplete',report_final=False,parallel_supervisor_error=repr(exc))
  save(C/'parallel-error.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
