import os,sys,json,csv,zipfile,ast
from pathlib import Path
from collections import deque
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path[:0]=[str(B),str(R/'code')]
import numpy as np
from compact_locality import geometry
from storage_slim import write,save
from evaluation.smoothness import score
layers=json.loads((R/'experiments/dtr-locality-20261010-v1/layer-definitions.json').read_text());ref=list(csv.DictReader((R/'experiments/dtr-locality-20261010-v1/layers-directions.csv').open()))
rows=[]
for mat in ['CrI3','NiBr2']:
 folder=B/'compact-validation'/(mat+'-v3');p=next((folder/'compact').glob('*.npz'))
 with np.load(p,allow_pickle=False) as a:
  sid=str(a['structure_id']);records=json.loads(str(a['records_json']));target=records[0]['target_index'];parts,hops,real,edgeid,valid=geometry(a,target)
  ii={r['state_id']:i for i,r in enumerate(records)};zero=next(r for r in records if r['profile']=='zero');center=a['data'][ii[zero['state_id']]];eid=a['element_edge_index'];cuts=layers[mat]['real_boundaries_A'];run='capacity-scan-gaussian-n96'
  for dr in ['tangent_1','tangent_2']:
   rs=sorted([r for r in records if r.get('direction')==dr],key=lambda r:(float(r['absolute_step']),int(r['sign'])));v=np.stack([a['data'][ii[r['state_id']]]-center for r in rs]);s=np.array([r['sign']*r['absolute_step'] for r in rs]);u=s/max(abs(s));d=np.column_stack([u,u*u,u*u*u]);c=np.linalg.lstsq(d,v,rcond=None)[0];res=v-d@c
   masks={('hop',str(h) if h<4 else '>=4'):parts['hopping']&(np.minimum(hops,4)==h) for h in layers[mat]['hop_nonempty_bins']};rb=np.searchsorted(cuts,real,side='right');masks.update({('real',str(h)):parts['hopping']&(rb==h) for h in range(len(cuts)+1)});masks.update({(sc,'onsite'):parts['onsite'] for sc in ['hop','real']})
   for (scheme,layer),mask in masks.items():
    value=float(np.linalg.norm(res[:,mask[eid]]))**2;r=next(r for r in ref if r['dataset']=='audit' and r['material']==mat and r['run_id']==run and r['structure_id']==sid and r['direction']==dr and r['distance']==scheme and r['layer']==layer);old=float(r['R_squared']);assert abs(value-old)<=1e-15
    rows.append(dict(material=mat,structure=sid,direction=dr,scheme=scheme,layer=layer,original_R_squared=old,compact_only_R_squared=value,difference=abs(old-value),bitwise=old==value))
write(B/'compact-locality-restored.csv',rows);save(B/'compact-locality-restored.json',dict(done=True,graph_or_raw_hdf5_read=False,rows=len(rows),max_difference=max(r['difference'] for r in rows),all_bitwise=all(r['bitwise'] for r in rows)))
print('RESTORED',len(rows),max(r['difference'] for r in rows))
