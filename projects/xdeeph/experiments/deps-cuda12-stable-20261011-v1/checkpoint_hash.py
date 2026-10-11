import os,sys,json,hashlib
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1')
from pathlib import Path
import orbax.checkpoint as ocp
import jax,numpy as np
B=Path(__file__).resolve().parent
plan=json.loads((B/'plan.json').read_text())
models=[dict(model=x['model'],epoch=x['epoch'],id=x['id']) for x in plan['bs1']]
m=json.loads((B.parent/'bs1-test-remeasure-20261010/manifest.json').read_text())
models += [dict(model=x['model_path'],epoch=x['checkpoint_epoch'],id=x['name']) for x in m['models'] if x['name'] in ['batch-4','wide-batch-4','wide-batch-4-long']]
rows=[]
for x in models:
 p=Path(x['model'])/'params/best.pytree'/f"epoch_{x['epoch']}"/'default'
 try:
  tree=ocp.StandardCheckpointer().restore(p)
  leaves,treedef=jax.tree_util.tree_flatten_with_path(tree)
  entries=[]
  for path,leaf in leaves:
   a=np.asarray(leaf);assert a.dtype.kind!='O'
   entries.append(dict(path=jax.tree_util.keystr(path),dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest()))
  rows.append(dict(**x,success=True,treedef=str(treedef),leaves=entries));print(x['id'],len(entries),flush=True)
 except Exception as e:rows.append(dict(**x,success=False,error=repr(e)));print(x['id'],repr(e),flush=True)
(B/f'checkpoint-{sys.argv[1]}.json').write_text(json.dumps(rows,indent=2)+'\n')
assert all(x['success'] for x in rows)
