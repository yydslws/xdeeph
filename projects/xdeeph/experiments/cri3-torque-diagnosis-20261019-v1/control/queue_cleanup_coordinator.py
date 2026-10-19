import json,time,subprocess,os,traceback
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph/bin/python'
def load(q):return json.loads(q.read_text())
def save(q,v):
 t=q.with_suffix('.scope-new');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(q)
scope=load(C/'reduced-scope.json');ms=load(E.parent/'tangential-response-matrix-20261018-v1/control/models.json');ms=[m for m in ms if m['material']=='CrI3' or m['id']=='NiBr2-G96-long'];sel=load(E.parent/'tangential-response-matrix-20261018-v1/control/selection.json')
roots=[]
for mi,si in scope['included']:
 m=ms[mi];roots.append(E/'tasks'/m['id']/sel[m['material']]['selected'][si]['id'])
roots += [E/'k-only'/s for s in scope['k_structures']]
try:
 while True:
  missing=[]
  for r in roots:
   if not (r/'completion.json').exists() or not (r/'resources.json').exists():missing.append(str(r.relative_to(E)));continue
   assert load(r/'completion.json')['done'];assert load(r/'resources.json')['passed']
  save(C/'queue-cleanup-progress.json',dict(done=not missing,remaining=missing,completed=len(roots)-len(missing),total=len(roots),timestamp=time.time()))
  if not missing:break
  for r in roots:
   receipt=r/'run/receipt.json'
   if receipt.exists():assert load(receipt).get('status')!='failed',('failed task',str(r),load(receipt).get('reason'))
  time.sleep(30)
 # Existing orchestration was not interrupted. Its scope-obsolete error is preserved.
 while True:
  active=[line.split()[0].split('=')[1] for line in subprocess.check_output(['scontrol','show','job','-o'],text=True).splitlines() if any('JobState='+state+' ' in line for state in ['RUNNING','COMPLETING','PENDING'])]
  if scope['legacy_coordinator'] not in active and scope['legacy_audit'] not in active:break
  if scope['legacy_coordinator'] not in active and scope['legacy_audit'] in active:
   save(E/'completion.json',dict(done=False,status='incomplete',reason='Legacy full-scope orchestration superseded; reduced results ready for final aggregation',report_final=False))
  time.sleep(20)
 auth=load(C/'queue-cleanup-append-authorization.json');note=C/'scope-reduction-20261019.md'
 import hashlib
 assert hashlib.sha256(note.read_bytes()).hexdigest()==auth['original_sha256']
 with note.open('a') as f:f.write(auth['append'])
 subprocess.run([PY,'-B',str(C/'reduced_analyze.py'),'final'],check=True)
 subprocess.run([PY,'-B',str(C/'queue_cleanup_final_audit.py')],check=True)
 assert load(C/'final-audit-completion.json')['done'];save(C/'queue-cleanup-finish.json',dict(done=True,job_id=os.environ['SLURM_JOB_ID']));print('REDUCED REPORT COMPLETE',flush=True)
except BaseException as e:
 save(C/'queue-cleanup-error.json',dict(error=repr(e),traceback=traceback.format_exc()));save(E/'completion.json',dict(done=False,status='reduced_scope_incomplete',error=repr(e),report_final=False));raise
