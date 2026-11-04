"""Read first saved states to verify reset before accepting the full sweep."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1')
from pathlib import Path
import json
import jax,numpy as np,orbax.checkpoint as ocp
E=Path(__file__).resolve().parents[1];rows=[]
for mult in [1,3,10]:
 d=E/'training'/f'lr{mult}'/'outputs-cached';out=next(d.iterdir())
 with ocp.StandardCheckpointer() as c:s=c.restore(out/'model/states/latest.pytree/epoch_5/default')
 counts=[dict(path=jax.tree_util.keystr(p),count=int(np.asarray(a).item())) for p,a in jax.tree_util.tree_flatten_with_path(s)[0] if np.asarray(a).size==1 and ('count' in jax.tree_util.keystr(p) or 'step' in jax.tree_util.keystr(p))]
 assert counts and all(r['count']==1500 for r in counts),(mult,counts)
 rows.append(dict(multiplier=mult,epoch=5,fresh_optimizer_verified=True,counters=counts))
(E/'control/epoch5-optimizer-reset.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2),flush=True)
