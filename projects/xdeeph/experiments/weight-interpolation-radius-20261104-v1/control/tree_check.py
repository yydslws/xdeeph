"""Read-only endpoint compatibility and weight distance; run on CPU Slurm."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
import json,hashlib,math
from pathlib import Path
import jax
import numpy as np
import orbax.checkpoint as ocp
E=Path(__file__).resolve().parents[1];C=E/'control'
def save(name,value): (C/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def restore(m,typ):
 with ocp.StandardCheckpointer() as c:return c.restore(Path(m['source_model'])/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"/'default')
def inspect(tree):
 return [dict(path=jax.tree_util.keystr(path),shape=list(np.asarray(a).shape),dtype=str(np.asarray(a).dtype),size=np.asarray(a).size) for path,a in jax.tree_util.tree_flatten_with_path(tree)[0]]
def digest(tree):
 rows=[]
 for path,a in jax.tree_util.tree_flatten_with_path(tree)[0]:
  ar=np.asarray(a);rows.append(dict(path=jax.tree_util.keystr(path),shape=list(ar.shape),dtype=str(ar.dtype),sha256=hashlib.sha256(ar.tobytes()).hexdigest()))
 return dict(sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),leaves=rows)
def main():
 assert os.environ.get('SLURM_JOB_ID')
 ms=json.loads((C/'endpoints.json').read_text());checks={};dist={};hashes={}
 for name,pair in [('A',ms[:2]),('B',ms[2:])]:
  a,b=[restore(m,'params') for m in pair];ia,ib=inspect(a),inspect(b)
  ok=ia==ib and jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b)
  checks[name]=dict(compatible=ok,A=ia,B=ib);save('tree-inspection.json',checks)
  assert ok,f'Path {name}: params leaf paths/shape/dtype mismatch; stop, no alignment'
  sums={}
  for (path,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(b)[0]):
   x=np.asarray(x);y=np.asarray(y);assert np.isfinite(x).all() and np.isfinite(y).all()
   group=jax.tree_util.keystr(path[:1]);v=sums.setdefault(group,[0.,0.]);xx=x.astype(np.complex128 if np.iscomplexobj(x) else np.float64);yy=y.astype(xx.dtype);v[0]+=float(np.vdot(xx,xx).real);v[1]+=float(np.vdot(xx-yy,xx-yy).real)
  def ratio(v):return dict(norm_A=math.sqrt(v[0]),norm_difference=math.sqrt(v[1]),relative_distance=math.sqrt(v[1]/v[0]) if v[0] else None)
  dist[name]=dict(overall=ratio([sum(v[i] for v in sums.values()) for i in [0,1]]),top_level_modules={k:ratio(v) for k,v in sums.items()})
  for m,t in zip(pair,[a,b]):hashes[m['id']]=digest(t)
  st=inspect(restore(pair[0],'states'));assert all(r['path'].startswith("[0][1]['inner_states']") or r['path']=="[1]['count']" for r in st),'Unclassified states'
  checks[name].update(states_A=st,states_policy='endpoint A optimizer states; no forward normalization statistics')
  print(name,dist[name]['overall'],flush=True)
 save('tree-inspection.json',checks);save('weight-distance.json',dist);save('endpoint-params-sha256.json',hashes);save('inspection-complete.json',dict(passed=True,job_id=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':main()
