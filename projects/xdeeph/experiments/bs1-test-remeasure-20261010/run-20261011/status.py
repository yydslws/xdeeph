from pathlib import Path
import json,subprocess
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text());rows=[]
for sf in OUT.glob('submission-*.json'):
 for x in json.loads(sf.read_text()):
  job=next(j for j in m['jobs'] if j['name']==x['name']);d=Path(job['directory']);rt=d/'runtime.json';bp=d/'actual-batches.json'
  rows.append({'name':job['name'],'id':x['job_id'],'success':json.loads(rt.read_text())['success'] if rt.exists() else None,'batches':len(json.loads(bp.read_text())) if bp.exists() else 0,'expected':len(job['expected_batches']),'outputs':len(list((d/'outputs').glob('*/dft/*/hamiltonian_pred.h5')))})
print(json.dumps(rows,indent=2))
subprocess.run(['squeue','-h','-j',','.join(r['id'] for r in rows),'-o','%i|%T|%M|%R'])
