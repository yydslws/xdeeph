"""Read-only job monitoring; never modifies or cancels Slurm jobs."""
from pathlib import Path
import json,time,subprocess
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text());submitted=json.loads((OUT/'submission-targets.json').read_text());jobs=[j for j in m['jobs'] if not j['calibration']]
last=None
while True:
 result=subprocess.run(['squeue','-h','-j',','.join(x['job_id'] for x in submitted),'-o','%i|%T|%R'],capture_output=True,text=True)
 queue={line.split('|')[0]:line.split('|')[1:] for line in result.stdout.strip().splitlines() if '|' in line}
 rows=[]
 for j,s in zip(jobs,submitted):
  d=Path(j['directory']);rt=d/'runtime.json';batch=d/'actual-batches.json';status=queue.get(s['job_id'],['ABSENT',''])[0]
  data=json.loads(rt.read_text()) if rt.exists() else None
  row={'name':j['name'],'job_id':s['job_id'],'queue_state':status,'runtime':data,'batches':len(json.loads(batch.read_text())) if batch.exists() else 0,'expected_batches':len(j['expected_batches']),'hdf5_outputs':len(list((d/'outputs').glob('*/dft/*/hamiltonian_pred.h5')))};rows.append(row)
  if data:row['state']='done' if data['success'] else 'failed'
  else:row['state']=status.lower()
 counts={state:sum(r['state']==state for r in rows) for state in sorted(set(r['state'] for r in rows))}
 (OUT/'monitor.json').write_text(json.dumps({'counts':counts,'jobs':rows},indent=2)+'\n')
 if counts!=last:print(json.dumps({'counts':counts,'done_models':sum(all(r['state']=='done' for r in rows if r['name'].rsplit('--bs',1)[0]==model) for model in set(r['name'].rsplit('--bs',1)[0] for r in rows))}),flush=True);last=counts
 if any(r['state']=='failed' for r in rows):print('FAILURE: '+json.dumps([r for r in rows if r['state']=='failed']),flush=True);break
 if all(r['state']=='done' for r in rows):print('ALL_DONE',flush=True);break
 if result.returncode:print('QUEUE_QUERY_ERROR: '+result.stderr,flush=True)
 time.sleep(30)
