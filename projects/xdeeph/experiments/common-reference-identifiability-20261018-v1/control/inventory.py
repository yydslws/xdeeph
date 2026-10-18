from ref_tasklib import *
p=Protect('inventory-sha256');rows=[]
paths=[M/'models/NiBr2-G96-long-seed43/per-structure.npz',M/'models/NiBr2-G96-long-seed44/per-structure.npz',M/'models/NiBr2-existing-G96-epoch661/per-structure.npz']
base=R/'results/NiBr2/energy-population-20261009-v1/models'
paths+=list(base.glob('*long/eigenvalues.npz'))+[R/'results/NiBr2/energy-population-20261009-v1/reference/eigenvalues.npz']
for path in paths:
 if not path.exists():continue
 a=p.arr(path);info={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in a.items()}
 if 'structures' in a:info['structure_count']=len(a['structures']);info['first_structures']=a['structures'][:5].astype(str).tolist()
 rows.append(dict(path=str(path),arrays=info));print(path,info,flush=True)
save(C/'saved-data-inventory.json',rows);p.finish()
