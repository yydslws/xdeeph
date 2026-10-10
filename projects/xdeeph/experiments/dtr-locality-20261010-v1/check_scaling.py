"""Verify every scaling output, including unused lambda tiers, using CPU reads."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv
from pathlib import Path
import h5py,numpy as np
R=Path('/share/lws/projects/xdeeph');O=Path(__file__).resolve().parent;rows=[]
for item in json.loads((R/'experiments/fp64-mechanism-20261009/scaling-submission.json').read_text()):
 m=json.loads((Path(item['folder'])/'manifest.json').read_text());d={p.parent.name:p for p in (Path(m['job_dir'])/'outputs').rglob('hamiltonian_pred.h5')};expected={r['state_id'] for r in m['combined_records']};errors=[];good=0
 for r in m['combined_records']:
  try:
   with h5py.File(d[r['state_id']],'r') as h:
    a=h['entries'][:];assert a.dtype==np.complex128;assert np.isfinite(a).all();h['atom_pairs'][:];h['chunk_boundaries'][:]
   good+=1
  except Exception as e:errors.append(r['state_id']+':'+repr(e))
 rows.append({'material':item['material'],'run_id':item['run_id'],'expected_all_lambda_files':len(expected),'present_files':len(d),'readable_complex128_files':good,'complete':set(d)==expected and good==len(expected),'errors':';'.join(errors)})
 print(item['material'],item['run_id'],good,'/',len(expected),flush=True)
with (O/'scaling-completeness.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
