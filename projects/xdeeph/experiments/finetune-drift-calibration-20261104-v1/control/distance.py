"""CPU-only exact tree comparisons and float64 distance accumulation."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1')
from pathlib import Path
import sys,json,math,hashlib
import numpy as np,jax,orbax.checkpoint as ocp
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path.insert(0,str(R/'experiments/weight-interpolation-radius-20261104-v1/control'))
from tree_check import restore,inspect,digest

def main():
 assert os.environ.get('SLURM_JOB_ID')
 manifest=json.loads((C/'manifest.json').read_text());ref=dict(source_model=manifest['source_record']+'/model',kind='latest',epoch=1246)
 a=restore(ref,'params');ia=inspect(a);results=[]
 for m in json.loads((C/'models.json').read_text()):
  b=restore(m,'params');assert ia==inspect(b) and jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b)
  sums={}
  for (path,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(b)[0]):
   xx=np.asarray(x).astype(np.complex128 if np.iscomplexobj(x) else np.float64);yy=np.asarray(y).astype(xx.dtype);assert np.isfinite(xx).all() and np.isfinite(yy).all()
   v=sums.setdefault(jax.tree_util.keystr(path[:1]),np.zeros(4));v+=np.array([np.vdot(xx,xx).real,np.vdot(yy,yy).real,np.vdot(xx,yy).real,np.vdot(xx-yy,xx-yy).real])
  def stats(v):return dict(reference_norm=math.sqrt(v[0]),norm=math.sqrt(v[1]),difference_norm=math.sqrt(v[3]),relative_distance=math.sqrt(v[3]/v[0]) if v[0] else None,cosine=v[2]/math.sqrt(v[0]*v[1]) if v[0]*v[1] else None)
  results.append(dict(id=m['id'],multiplier=m['multiplier'],learning_rate=m['lr'],epoch=m['new_epoch'],checkpoint_epoch=m['epoch'],overall=stats(sum(sums.values())),top_level_modules={k:stats(v) for k,v in sums.items()},params_digest=digest(b)['sha256']))
 (C/'weight-distance.json').write_text(json.dumps(results,indent=2)+'\n')
 if not (C/'source-sha256-after.json').exists():
  src=json.loads((C/'source-sha256-before.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in src.items());(C/'source-sha256-after.json').write_text(json.dumps(dict(unchanged=True,files=src),indent=2)+'\n')
if __name__=='__main__':main()
