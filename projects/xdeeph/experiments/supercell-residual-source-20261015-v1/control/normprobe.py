import numpy as np,json,re
from pathlib import Path
E=Path('/share/lws/projects/xdeeph/experiments/supercell-residual-source-20261015-v1');C=E/'control';scratch=Path(json.loads((C/'scratch.json').read_text())['path']);rows=[]
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 for cell in ['3x3','6x3']:
  d=scratch/(mid+'-'+cell)
  if not (d/'capture/modules.json').exists():continue
  calls=json.loads((d/'capture/modules.json').read_text())[0]['calls'];b=np.load(d/'capture/batch-0.npz');N=len(b['x']);g=b['global_edges_batch'][b['edge_sort_index']][:-N];real=g>=0
  for m in calls:
   if m['class_name']!='TRLayerNorm':continue
   x=np.load(d/f'capture/0-{m["order"]}-1.npy');y=np.load(d/f'capture/0-{m["order"]}-0.npy');groups={p:[] for p in 'EO'};offset=0
   for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',m['attributes']['irreps']):
    dim=int(l)*2+1;size=int(mul)*dim;groups[p].append((offset,offset+size,dim));offset+=size
   for p,ch in groups.items():
    q=sum(np.sum(x[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in ch)/len(ch);c=len(x)/1053;u=np.concatenate([x[:,lo:hi].ravel() for lo,hi,dim in ch]);v=np.concatenate([y[:,lo:hi].ravel() for lo,hi,dim in ch]);pred=u/np.sqrt(q.sum())*np.sqrt(c)
    rows.append(dict(model=mid,cell=cell,path=m['path'],sector=p,Qreal=float(q[real].sum()),Qpadding=float(q[~real].sum()),real_rows=int(real.sum()),padding_rows=int((~real).sum()),formula_relative=float(np.linalg.norm(v-pred)/np.linalg.norm(v))))
(C/'norm-formula.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
