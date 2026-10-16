"""Read old experiment receipts and create updater-compatible provenance records; no submission."""
from pathlib import Path
import json,re,hashlib,datetime
R=Path('/share/lws/projects/xdeeph'); C=R/'control/status-20261017'; out=R/'control/evaluations/experiment-receipts-20261017';out.mkdir(parents=True,exist_ok=True)
records={}; sources=[]; excluded=[]
def walk(x,p,e,trail=''):
 if isinstance(x,list):
  for i,v in enumerate(x):walk(v,p,e,f'{trail}/{i}')
 elif isinstance(x,dict):
  command=x.get('command',[]); cmd=' '.join(map(str,command)) if isinstance(command,list) else str(command)
  if '--test-only' in cmd: excluded.append({'source':str(p.relative_to(R)),'pointer':trail,'reason':'dry run'});return
  for k,v in x.items():
   key=k.lower(); jobkey=(key in {'job','jobs','job_id','job_ids','collector','pilot','inference','summary','train','training_job'} or key.endswith(('_job','_job_id','_jobs')))
   vals=v if isinstance(v,list) else [v]
   # Flat material/node maps in submission receipts are actual parsable job responses.
   if re.fullmatch(r'(CrI3|NiBr2|qdd\w+)',k):jobkey=True
   if jobkey:
    for value in vals:
     if isinstance(value,bool):continue
     match=re.fullmatch(r'(\d{4,})(?:_(\d+))?',str(value))
     if not match:continue
     jid=str(value); rec=records.setdefault((e,jid),{'job_id':jid,'experiment':e,'source_receipts':[]})
     ref={'path':str(p.relative_to(R)),'json_pointer':f'{trail}/{k}'}
     if ref not in rec['source_receipts']:rec['source_receipts'].append(ref)
     array=x.get('indices',x.get('array_indices',x.get('array')))
     m=re.search(r'--array[= ]([^ ]+)',cmd)
     if array is None and m:array=m.group(1).split('%')[0]
     if array is not None and key in {'job','job_id','array_job','array_job_id','inference'}:rec['indices']=array
     rec['submitted_at']=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat()
     rec['status']='historical receipt; terminal state requires independent evidence'
   if isinstance(v,(dict,list)):walk(v,p,e,f'{trail}/{k}')
for e in sorted((R/'experiments').iterdir()):
 if not any('202610'+str(i) in e.name for i in range(11,17)):continue
 for p in sorted((e/'control').glob('*submission*.json')):
  data=json.loads(p.read_text());sources.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()});walk(data,p,e.name)
for (e,j),d in records.items():
 target=out/e;target.mkdir(exist_ok=True);(target/f'submission-{j}.json').write_text(json.dumps(d,indent=2)+'\n')
(C/'registered-sources.json').write_text(json.dumps({'records':len(records),'source_files':sources,'excluded_dry_runs':excluded,'policy':'No job submission; known array specs retained, unrecorded indices not invented.'},indent=2)+'\n')
print(len(records),'records from',len(sources),'receipts')
