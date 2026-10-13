import json,time,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent.parent
rr=[]
for p in sorted((E/'tasks').glob('*/receipt.json')):
 d=json.loads(p.read_text());rr.append(dict(task=p.parent.name,status=d['status'],reason=d.get('reason'),node=d['hostname'],scratch=d['scratch']))
print(json.dumps(dict(time=time.time(),done=sum(r['status']=='done' for r in rr),started=len(rr),failed=[r for r in rr if r['status']=='failed'],tasks=rr,completed=(E/'completion.json').exists()),indent=2))
print(subprocess.check_output(['squeue','-u','lws','-o','%i %j %T %M %N'],text=True))
