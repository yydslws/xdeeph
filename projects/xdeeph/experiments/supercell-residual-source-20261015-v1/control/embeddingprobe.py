import json,numpy as np
from pathlib import Path
E=Path('/share/lws/projects/xdeeph/experiments/supercell-residual-source-20261015-v1');C=E/'control';scratch=Path(json.loads((C/'scratch.json').read_text())['path']);out=[]
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 for cell in ['3x3','6x3']:
  d=scratch/(mid+'-'+cell);b=np.load(d/'capture/batch-0.npz');N=len(b['x']);edges=b['edge_index'][:,:-N]
  for leaf in range(6):
   y=np.load(d/f'capture/0-5-{leaf}.npy');x=np.load(d/f'capture/0-6-{leaf}.npy')
   for axis in [0,1]:
    pred=np.zeros_like(y);np.add.at(pred,edges[axis],x);alpha=float(np.vdot(pred,y).real/max(np.vdot(pred,pred).real,1e-300));error=float(np.linalg.norm(y-alpha*pred)/max(np.linalg.norm(y),1e-300));out.append(dict(model=mid,cell=cell,leaf=leaf,endpoint=axis,best_scalar=alpha,fit_relative=error,sum_relative=float(np.linalg.norm(y-pred)/max(np.linalg.norm(y),1e-300)),padding_norm=float(np.linalg.norm(y[-2:]))))
(C/'embedding-sum-formula.json').write_text(json.dumps(out,indent=2))
print('max best-fit relative source',max(r['fit_relative'] for r in out if r['endpoint']==0));print('max best-fit relative target',max(r['fit_relative'] for r in out if r['endpoint']==1));print('sample',out[:4])
