"""One user-authorized unchanged retry of the previously failing read; no diagnosis."""
import hashlib,io,json,time,traceback,zipfile
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/synthetic-shift-task-vector-20261104-v1';C=E/'control'
receipt=C/'metadata-retry-once.json'
assert not receipt.exists(), 'Authorized retry already used'
receipt.write_text(json.dumps(dict(status='started',attempt=1,time_unix=time.time()),indent=2)+'\n')
graph=Path('/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
try:
 with zipfile.ZipFile(graph) as z:
  def arr(k): return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
  meta={k:arr(k).tolist() for k in [n[:-4] for n in z.namelist() if n.endswith('.npy') and ('orbital' in n.lower())]}
except Exception as exc:
 result=dict(status='failed_stopped',attempt=1,time_unix=time.time(),error=repr(exc),unchanged_operation=True,allow_pickle=False,no_further_retry=True)
 (C/'metadata-retry-once-traceback.txt').write_text(traceback.format_exc())
else:
 result=dict(status='passed',attempt=1,time_unix=time.time(),metadata=meta)
receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
