import json,h5py,numpy as np
from pathlib import Path
p=Path(__file__).parent/'crossing';m=json.load(open(p/'manifest.json'));idx={f.parent.name:f for f in (p/'job/outputs').rglob('hamiltonian_pred.h5')}
for edge in [280,278,473,12]:
 for root in [0,1]:
  for scale in ['coarse','fine']:
   r=[r for r in m['records']if r['edge']==edge and r['root_index']==root and r['scale']==scale][49:52]
   if any(v['state_id']not in idx for v in r):continue
   ys=[]
   for v in r:
    with h5py.File(idx[v['state_id']])as h:
     b=h['chunk_boundaries'][:];ys.append(h['entries'][b[edge]:b[edge+1]])
   x=np.array([v['serialized_angle_deg']for v in r]);d=np.diff(np.stack(ys),axis=0)/np.diff(x)[:,None]
   print(edge,root,scale,'increments',np.linalg.norm(np.diff(ys,axis=0),axis=1),'slope change',np.linalg.norm(d[1]-d[0]))
