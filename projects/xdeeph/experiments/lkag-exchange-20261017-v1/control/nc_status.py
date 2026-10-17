"""Read-only, task-scoped progress snapshot."""
import json,subprocess
from pathlib import Path
from prepare import E,C,save
plan=json.loads((C/'nc-full-submission.json').read_text());jobs=plan['jobs'];done=0;responses=0;stages={};missing=[]
sel=json.loads((C/'selection.json').read_text())
for j in jobs:
 sid=sel['NiBr2' if j['model'].startswith('Ni') else 'CrI3']['selected'][j['structureindex']]['id'];root=E/'noncollinear/full'/j['model']/sid
 if (root/'completion.json').exists():done+=int(json.loads((root/'completion.json').read_text())['done'])
 for name in ['DFT','model','oracle']:
  p=root/name/'result.json'
  if p.exists():responses+=1
  hist=root/name/'convergence.json'
  if hist.exists():
   try:
    r=json.loads(hist.read_text());key=name+':'+r[-1]['kind'];stages[key]=stages.get(key,0)+1
   except (json.JSONDecodeError,IndexError):pass
out=subprocess.check_output(['squeue','-h','-j',','.join(j['job_id'] for j in jobs),'-o','%i|%T|%M|%R'],text=True);states={};active=set()
for line in out.splitlines():
 fields=line.split('|');states[fields[1]]=states.get(fields[1],0)+1;active.add(fields[0])
for j in jobs:
 if j['job_id'] in active:continue
 mat='NiBr2' if j['model'].startswith('Ni') else 'CrI3';sid=sel[mat]['selected'][j['structureindex']]['id'];root=E/'noncollinear/full'/j['model']/sid
 if not (root/'completion.json').exists():missing.append(j)
r=dict(full_tasks_done=done,full_tasks_total=38,full_responses_done=responses,full_responses_total=114,states=states,stages=stages,not_active_without_completion=missing);save(E/'noncollinear/progress.json',r);print(json.dumps(r,ensure_ascii=False))
