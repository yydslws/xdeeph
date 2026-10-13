import os,json,re,hashlib
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
from pathlib import Path
import numpy as np
import jax,orbax.checkpoint as ocp
C=Path(__file__).resolve().parent
src=next((C/'training/outputs').glob('*/model'))
history={int(e):float(v) for e,v in re.findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',(src.parent/'deepx.log').read_text())}
rows=[]
for kinddir in sorted((src/'params').iterdir()):
 for ep in sorted(kinddir.glob('epoch_*'),key=lambda p:int(p.name[6:])):
  epoch=int(ep.name[6:]);row=dict(kind=kinddir.name.removesuffix('.pytree'),epoch=epoch,validation_mae=history[epoch],files=[])
  for typ in ['params','states']:
   p=src/typ/kinddir.name/ep.name
   assert p.is_dir() and (p/'_CHECKPOINT_METADATA').is_file(),p
   meta=json.loads((p/'_CHECKPOINT_METADATA').read_text());assert meta['commit_timestamp_nsecs'] is not None
   with ocp.StandardCheckpointer() as ckpt:tree=ckpt.restore(p/'default')
   leaves=jax.tree.leaves(tree);assert leaves
   arrays=[np.asarray(x) for x in leaves if hasattr(x,'dtype')]
   assert all(np.isfinite(x).all() for x in arrays if np.issubdtype(x.dtype,np.number))
   row[typ]=dict(readable=True,leaves=len(leaves),array_bytes=sum(x.nbytes for x in arrays))
   for f in sorted(p.rglob('*')):
    if f.is_file():
     h=hashlib.sha256()
     with f.open('rb') as fh:
      for b in iter(lambda:fh.read(8*2**20),b''):h.update(b)
     row['files'].append(dict(path=str(f),bytes=f.stat().st_size,sha256=h.hexdigest()))
   del tree,leaves,arrays
  rows.append(row);print(row['kind'],epoch,'params/states restored, finite',flush=True)
final=max(history);periodic=[r['epoch'] for r in rows if r['kind']=='latest' and r['epoch']!=1]
report=dict(final_epoch=final,save_interval=89,periodic_epochs=periodic,periodic_count=len(periodic),next_periodic_epoch=89*(len(periodic)+1),initialization_epoch=1,initialization_excluded=True,checkpoints=rows,all_readable=True,reason='14*89=1246 <=1322; 15*89=1335 >1322; training completed normally')
(C/'checkpoint-integrity-20261013.json').write_text(json.dumps(report,indent=2))
