import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1')
from pathlib import Path
import sys,json
import numpy as np,jax,orbax.checkpoint as ocp
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C))
from distance import main as distance
rows=[]
for m in json.loads((C/'models.json').read_text()):
 with ocp.StandardCheckpointer() as c:state=c.restore(Path(m['source_model'])/'states/latest.pytree'/f"epoch_{m['epoch']}"/'default')
 counts=[]
 for path,x in jax.tree_util.tree_flatten_with_path(state)[0]:
  name=jax.tree_util.keystr(path);a=np.asarray(x)
  if a.size==1 and ('count' in name or 'step' in name):counts.append(dict(path=name,value=int(a.item())))
 expected=m['new_epoch']*300;assert counts,(m['id'],'missing optimization counters')
 assert all(r['value']==expected for r in counts),(m['id'],expected,counts)
 rows.append(dict(model=m['id'],fresh_optimizer_verified=True,expected_steps=expected,counters=counts))
(C/'optimizer-reset-verification.json').write_text(json.dumps(rows,indent=2)+'\n')
distance()
