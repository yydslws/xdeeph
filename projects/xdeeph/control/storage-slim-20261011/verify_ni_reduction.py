"""Validate new single-point Ni aggregate from preserved old spectral NPZ."""
import os,sys,json,importlib.util,zipfile,csv
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path[:0]=[str(B),str(R/'code')]
import numpy as np
from storage_slim import Task,protect,save,write
from checkpoint_ni_aggregate import aggregate
spec=importlib.util.spec_from_file_location('old_ni',R/'control/checkpoint-learning-20261010-v1/task.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
plan=old.read(old.C/'plan.json');points=[p for p in plan['points'] if p['material']=='NiBr2'];p=points[0]
with Task('ni-reduction-only',B/'ni-reduction-validation',peak_bytes=2**20) as t:
 (t.dest/'structures').mkdir()
 with zipfile.ZipFile(p['graph']) as z:ids=list(map(str,old.read_npy(z,'__info__:all_structure_id.npy')))
 sources=[old.OUT/'structures'/f'{sid}.npz' for sid in ids];t.hashes.update(protect([*sources,old.OUT/'checkpoint-summary.csv',old.OUT/'band-exchange-Huber.csv',old.OUT/'onsite-contributions.csv',old.OUT/'attribution-closure.csv',old.OUT/'structure-energies-and-MAE.csv']))
 for sid,src in zip(ids,sources):
  with np.load(src,allow_pickle=False) as z:
   data={k:z[k] for k in z.files}
  for k in ['prediction','first_order','MAE','source_hashes']:data[k]=data[k][:1]
  np.savez_compressed(t.dest/'structures'/f'{sid}.npz',**data)
 aggregate(old,plan,p,t)
 rows=[]
 for name in ['band-exchange-Huber.csv','onsite-contributions.csv','attribution-closure.csv','structure-energies-and-MAE.csv']:
  a=[r for r in csv.DictReader((old.OUT/name).open()) if r['label']==p['label'] and int(r['epoch'])==p['epoch'] and r['mode']==p['mode']];b=list(csv.DictReader((t.dest/name).open()));assert len(a)==len(b)
  for i,(x,y) in enumerate(zip(a,b)):
   for k in y:
    try:xx=float(x[k]);yy=float(y[k])
    except ValueError:assert x[k]==y[k];continue
    assert abs(xx-yy)<=1e-15,(name,k,xx,yy)
    rows.append(dict(table=name,row=i,field=k,old=xx,new=yy,difference=abs(xx-yy),bitwise=xx==yy))
 write(t.dest/'compare.csv',rows)
 # Not inference; no compact raw is present. Preserve scratch explicitly, no cleanup.
 t.receipt['status']='reduction_validation_only';save(t.dest/'validation.json',dict(done=True,comparisons=len(rows),all_bitwise=all(x['bitwise'] for x in rows),max_difference=max(x['difference'] for x in rows),new_inference=False));t.receipt['compact']=[dict(note='validation-only: no inference/no deletions')]
 # Prevent failure handler for this successful non-inference verification.
 t.receipt['status']='done';save(t.dest/'receipt.json',t.receipt)
print('NI_REDUCTION_PASS',len(rows))
