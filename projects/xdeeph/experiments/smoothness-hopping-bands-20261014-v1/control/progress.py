import json,subprocess,time
from pathlib import Path
E=Path(__file__).resolve().parent.parent;C=E/'control'
def snapshot():
 done=[];failed=[];started=[]
 for i in range(96):
  p=E/'tasks'/f'{i:04d}'
  if (p/'receipt.json').exists():
   r=json.loads((p/'receipt.json').read_text());started.append(i)
   if r['status']=='failed':failed.append(i)
   if r['status']=='done' and (p/'completion.json').exists():done.append(i)
 jobs=subprocess.check_output(['squeue','-j','21939,22036,22037','-r','-h','-o','%i %T %N %R'],text=True).splitlines()
 points=sum(1 for p in (E/'tasks').glob('*/*__direction-*.npz'));v=dict(extracted_points=points,total_points=2880,time=time.time(),done=len(done),done_task_indices=done,started=len(started),failed=failed,jobs=jobs)
 (C/'progress.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(dict(done=len(done),extracted_points=points,total_points=2880,started=len(started),failed=failed,queued_or_running_jobs=len(jobs))))
 return v
if __name__=='__main__':snapshot()
