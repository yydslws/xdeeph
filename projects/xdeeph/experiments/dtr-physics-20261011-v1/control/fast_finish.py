import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/share/lws/projects/xdeeph/experiments/dtr-physics-20261011-v1/control/mpl')
from pathlib import Path
base=Path('/share/lws/projects/xdeeph/experiments/dtr-physics-20261011-v1');source=(base/'control/analyze.py').read_text();prefix=source[:source.index('plans=js(')];env={};exec(compile(prefix,'analysis-prefix','exec'),env)
exec("hashes=json.loads((D/'preservation-check.json').read_text())['before'];df=pd.read_csv(D/'model-checkpoint-metrics.csv');rows=df.to_dict('records');jcols=[c for c in df if c.startswith('J13_') and c!='J13_mechanism_source'];rng=np.random.default_rng(20261011);corr=[]",env)
fast=r'''
def arrcoef(vals,stage,partial):
 if len(vals)<3:return np.nan
 if partial:
  x=np.empty(len(vals));y=np.empty(len(vals))
  for st in np.unique(stage):
   ix=stage==st;a=rankdata(vals[ix,0]);b=rankdata(vals[ix,1]);x[ix]=a-a.mean();y[ix]=b-b.mean()
 else:x=rankdata(vals[:,0]);y=rankdata(vals[:,1])
 if np.std(x)==0 or np.std(y)==0:return np.nan
 return float(np.corrcoef(x,y)[0,1])
for jc in jcols:
 err='error__'+jc
 for a,b in [('DTR_wide_geometric',err),('validation_MAE',err),('DTR_wide_geometric','validation_MAE')]:
  data=df.dropna(subset=[a,b]);groups=[('all',data,False),('short',data[data.stage=='short'],False),('long',data[data.stage=='long'],False),('stage_rank_partial',data,True)]
  groups += [('trajectory:'+t,g.sort_values('epoch'),False) for t,g in data[data.trajectory.fillna('')!=''].groupby('trajectory') if len(g)>2]
  for label,g,partial in groups:
   if len(g)<3:continue
   clusters=g.cluster.unique();boot=[];vals=g[[a,b]].to_numpy();stage=g.stage.to_numpy();cluster_indices={c:np.flatnonzero(g.cluster.to_numpy()==c) for c in clusters}
   if len(clusters)>1:
    for _ in range(2000):
     draw=rng.choice(clusters,len(clusters),replace=True);ix=np.concatenate([cluster_indices[c] for c in draw]);v=arrcoef(vals[ix],stage[ix],partial)
     if np.isfinite(v):boot.append(v)
   lo,hi=np.quantile(boot,[.025,.975]) if boot else (np.nan,np.nan)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');p=float(spearmanr(g[a],g[b]).pvalue) if not partial else np.nan
   corr.append(dict(J_definition=jc,scope=label,x=a,y=b,n=len(g),independent_clusters=len(clusters),rho=arrcoef(vals,stage,partial),CI95_low=lo,CI95_high=hi,bootstrap_valid=len(boot),p_descriptive=p,interval_note='trajectory cluster bootstrap 2000; seed20261011' if boot else 'single trajectory cluster: CI not identifiable; do not resample autocorrelated epochs as independent'))
 print('FINISHED_DEFINITION',jc,flush=True)
'''
exec(compile(fast,'optimized-cluster-bootstrap','exec'),env)
exec(compile(source[source.index('ct=pd.DataFrame(corr)'):],'analysis-report','exec'),env)
