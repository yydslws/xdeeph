"""Sequential gates for the authorized CPU experiment. Never skips a failed gate."""
import json,time,subprocess,traceback
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph/bin/python'
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def wait_tasks(jobs):
 while True:
  failed=[];done=[]
  for j in jobs:
   mi,si,phase=j['mi'],j['si'],j['phase'];m=load(C/'models.json')[mi];sid='129' if phase=='reproduce' else load(C/'selection.json')[m['material']]['selected'][si]['id'];root=E/'tasks'/phase/m['id']/sid
   if (root/'completion.json').exists() and load(root/'completion.json')['done']:done.append(j['job_id']);continue
   if (root/'run/receipt.json').exists() and load(root/'run/receipt.json')['status']=='failed':failed.append(j['job_id'])
  if failed:raise RuntimeError('failed tasks '+str(failed))
  save(C/'driver-status.json',dict(phase=jobs[0]['phase'],done=done,total=len(jobs),timestamp=time.time()))
  if len(done)==len(jobs):return
  ids=','.join(j['job_id'] for j in jobs if j['job_id'] not in done)
  active=subprocess.check_output(['squeue','-h','-j',ids,'-o','%i'],text=True).split()
  if not active:raise RuntimeError('jobs left queue without verified completion '+ids)
  time.sleep(25)
def main():
 wait_tasks([dict(job_id='30045',mi=0,si=0,phase='reproduce')]);assert load(E/'tasks/reproduce/NiBr2-G96-long/129/reproduction.json')['passed']
 for phase in ['pilot','full']:
  if not (C/(phase+'-submission.json')).exists():subprocess.run([PY,'-B',str(C/'submit.py'),phase],check=True)
  wait_tasks(load(C/(phase+'-submission.json'))['jobs'])
 subprocess.run([PY,'-B',str(C/'aggregate.py')],check=True)
 save(C/'driver-status.json',dict(phase='complete',done=True,timestamp=time.time()))
if __name__=='__main__':
 try:main()
 except BaseException as err:
  save(C/'driver-error.json',dict(error=repr(err),traceback=traceback.format_exc(),timestamp=time.time()));raise
