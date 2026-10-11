import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
D=Path('/share/lws/projects/xdeeph/experiments/dtr-physics-20261011-v1');rr=list(csv.DictReader((D/'model-checkpoint-metrics.csv').open()));j='error__J13_mechanism_train300_Huber_all_direction_only_valence109_288';rng=np.random.default_rng(20261011);out=[]
def coef(vals,stage,partial):
 if partial:
  x=np.empty(len(vals));y=np.empty(len(vals))
  for s in np.unique(stage):
   ix=stage==s;a=rankdata(vals[ix,0]);b=rankdata(vals[ix,1]);x[ix]=a-a.mean();y[ix]=b-b.mean()
 else:x=rankdata(vals[:,0]);y=rankdata(vals[:,1])
 if x.std()==0 or y.std()==0:return np.nan
 return float(np.corrcoef(x,y)[0,1])
for a,b in [('DTR_wide_geometric',j),('validation_MAE',j),('DTR_wide_geometric','validation_MAE')]:
 for scope in ['all','short','long','stage_rank_partial']:
  rows=[r for r in rr if scope not in ['short','long'] or r['stage']==scope];v=np.array([[float(r[a]),float(r[b])] for r in rows]);stage=np.array([r['stage'] for r in rows]);clusters=list(dict.fromkeys(r['cluster'] for r in rows));indices={c:np.array([i for i,r in enumerate(rows) if r['cluster']==c]) for c in clusters};samples=[]
  for k in range(2000):
   drawn=rng.choice(clusters,len(clusters),replace=True);ix=np.concatenate([indices[c] for c in drawn]);rho=coef(v[ix],stage[ix],scope=='stage_rank_partial')
   if np.isfinite(rho):samples.append(rho)
  lo,hi=np.quantile(samples,[.025,.975]);out.append(dict(scope=scope,x=a,y=b,rho=coef(v,stage,scope=='stage_rank_partial'),CI95_low=lo,CI95_high=hi))
with (D/'control/primary-ci-preview.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print(out)
