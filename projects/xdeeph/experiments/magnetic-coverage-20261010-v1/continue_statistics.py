"""CPU-only, read-only source magnetic coverage analysis. All writes confined to OUT."""
import os
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph'); OUT=Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(OUT/'mpl'))
import sys,json,hashlib,zipfile,io,itertools,warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import to_cartesian,tangent_basis,from_cartesian
warnings.filterwarnings('ignore',message='An input array is constant')
protected={}; checks=[]; inventory=[]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def protect(p):
 p=Path(p).resolve();assert p.exists(),p
 if str(p) not in protected:
  protected[str(p)]=sha(p);print('HASH',p,flush=True)
 return p
def read(p):return json.loads(protect(p).read_text())
def csv(p):return pd.read_csv(protect(p))
def arr(z,i,f):return np.load(io.BytesIO(z.read(f'{i}:{f}.npy')),allow_pickle=False)
def digest(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()
def save(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def checkpoint():save('preservation-check.json',dict(status='running',before=protected,after={},checks=checks))
def resolve_graph(p,material,profile=None):
 p=Path(p)
 if p.exists():return p
 if profile:
  base=ROOT/f'results/{material}/evaluations-v3'
  found=list(base.glob(f'**/inputs/{profile}/graph/*.npz'))
  if material=='CrI3':found=[f for f in found if 'magnetic-smoothness' in str(f)]
  if len(found)==1:return found[0]
  # Original migrated common benchmark location.
  for f in found:
   if 'capacity-scan-20260929' in str(f):return f
 raise FileNotFoundError(str(p))
def profile_archive(m,profile,mat):
 p=Path(m['profiles'][profile]['graph_path'])
 if not p.exists() and m.get('combined_graph'):p=Path(m['combined_graph'])
 p=resolve_graph(p,mat,profile);z=zipfile.ZipFile(protect(p));ids=arr(z,'__info__','all_structure_id').astype(str);return z,{sid:i for i,sid in enumerate(ids)}
def runbasis(run):
 if 'default128' in run:return 'G128'
 import re
 m=__import__('re').search(r'(gaussian|bessel)-n(\d+)',run)
 return ('G' if m[1]=='gaussian' else 'B')+m[2]

import pickle
with (OUT/'coverage-stage.pkl').open('rb') as f:globals().update(pickle.load(f))
# Structure-cluster bootstrap, exact weighted Spearman ranks (ties are reranked for
# every resample, including duplicated clusters). RNG is fixed independently per pair.
def rho(x,y):
 if np.ptp(x)<1e-14 or np.ptp(y)<1e-14:return np.nan
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean();return float(a@b/np.sqrt((a@a)*(b@b)))
def wranks(values,weights):
 order=np.argsort(values,kind='stable');s=values[order];starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1];counts=np.add.reduceat(weights[:,order],starts,axis=1);ranks=np.cumsum(counts,axis=1)-.5*counts+.5
 inv=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(s)]));result=np.empty_like(weights,dtype=float);result[:,order]=ranks[:,inv];return result
def wcorr(rx,ry,w):
 total=w.sum(1);mx=(w*rx).sum(1)/total;my=(w*ry).sum(1)/total;x=rx-mx[:,None];y=ry-my[:,None];num=(w*x*y).sum(1);den=np.sqrt((w*x*x).sum(1)*(w*y*y).sum(1));return np.divide(num,den,out=np.full(len(w),np.nan),where=den>1e-20)
def residualize(v,z,w=None):
 z=np.column_stack([np.ones(len(v)),z]);return v-z@np.linalg.lstsq(z,v,rcond=None)[0]
def partial(x,y,z):
 if np.ptp(x)<1e-14:return np.nan
 zz=np.column_stack([rankdata(z[:,j]) for j in range(z.shape[1])]);a=residualize(rankdata(x),zz);b=residualize(rankdata(y),zz)
 if np.std(a)<1e-10 or np.std(b)<1e-10:return np.nan
 return np.corrcoef(a,b)[0,1]
metrics=[f'{kind}_{suffix}' for kind in ['single','absolute','relative'] for suffix in ['path_max','path_mean','knn10_distance','knn30_distance','knn100_distance','k10_projection','k30_projection','k100_projection','k10_fraction','k30_fraction','k100_fraction']]
# Higher distances mean less coverage; projections/fractions mean more coverage.
correlations=[];groups=[];boot_store={};details=[]
for (mat,proto,basis,seed),g in data[data.stage=='long'].groupby(['material','protocol','basis','seed']):
 g=g.sort_values(['structure_id','atom','direction']);sids=sorted(g.structure_id.unique());codes=np.array([sids.index(s) for s in g.structure_id]);ns=len(sids);counts=np.random.default_rng(20261012).multinomial(ns,np.full(ns,1/ns),size=2000);weights=counts[:,codes].astype(float);targets=['R','R_ratio','short_R','DTR','DTR_ratio'];yv={t:g[t].to_numpy(float) for t in targets}
 ryboot={t:wranks(yv[t],weights) for t in targets} if ns>4 else {}
 rystruct={t:wranks(np.array([yv[t][codes==j].mean() for j in range(ns)]),counts) for t in targets} if ns>4 else {}
 # Reserve source hashes before potentially long statistical pass.
 print('CORRELATE',mat,proto,basis,seed,len(g),flush=True)
 partial_cache={}
 if ns>4:
  for kk in ['single','absolute','relative']:
   zz=g[['train_siblings',kk+'_structure_center']].to_numpy(float)
   rz=np.stack([wranks(zz[:,j],weights) for j in range(zz.shape[1])],axis=-1)
   design=np.concatenate([np.ones((*weights.shape,1)),rz],axis=-1)
   gram=np.einsum('bni,bn,bnj->bij',design,weights,design);pinv=np.linalg.pinv(gram,rcond=1e-12)
   eycache={}
   for tt in targets:
    ry=ryboot[tt];by=np.einsum('bij,bj->bi',pinv,np.einsum('bni,bn,bn->bi',design,weights,ry));eycache[tt]=ry-np.einsum('bni,bi->bn',design,by)
   partial_cache[kk]=(design,pinv,eycache)
 for metric in metrics:
  xv=g[metric].to_numpy(float);kind=metric.split('_')[0];z=g[['train_siblings',kind+'_structure_center']].to_numpy(float)
  within={t:np.array([rho(xv[codes==j],yv[t][codes==j]) for j in range(ns)]) for t in targets}
  xx=np.array([xv[codes==j].mean() for j in range(ns)]);yy={t:np.array([yv[t][codes==j].mean() for j in range(ns)]) for t in targets}
  # Eight-point sets are descriptive only: no confidence intervals/significance.
  if ns>4:
   rx=wranks(xv,weights);rxs=wranks(xx,counts)
   design,pinv,eycache=partial_cache[kind];bx=np.einsum('bij,bj->bi',pinv,np.einsum('bni,bn,bn->bi',design,weights,rx));ex=rx-np.einsum('bni,bi->bn',design,bx)
  for t in targets:
   for scope in ['all','within','structure','partial']:
    if scope=='all':point=rho(xv,yv[t])
    elif scope=='within':point=float(np.nanmedian(within[t])) if np.isfinite(within[t]).any() else np.nan
    elif scope=='structure':point=rho(xx,yy[t])
    else:point=partial(xv,yv[t],z)
    boots=np.full(2000,np.nan)
    if ns>4 and np.isfinite(point):
     if scope=='all':boots=wcorr(rx,ryboot[t],weights)
     elif scope=='structure':boots=wcorr(rxs,rystruct[t],counts)
     elif scope=='within':
      # Median of per-structure correlations; selected structures retain all directions.
      draw=np.array([np.repeat(within[t],c) for c in counts]);boots=np.nanmedian(draw,axis=1)
     else:
      # Rank partial correlation: project out sibling count and center distance in each weighted resample.
      boots=wcorr(ex,eycache[t],weights)
    finite=boots[np.isfinite(boots)];lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
    row=dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,target=t,scope=scope,rho=point,CI95_low=lo,CI95_high=hi,n_directions=len(g),n_structures=ns,n_bootstrap_valid=len(finite),note='只能看趋势；不做显著性/区间' if ns==4 else '2000 structure cluster bootstrap; RNG20261012')
    correlations.append(row);boot_store[mat,proto,basis,int(seed),metric,t,scope]=boots
   if t=='R_ratio':
    for j,s in enumerate(sids):details.append(dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,structure_id=s,within_rho=within[t][j]))
  # Quantile bins retain ties; no splitting identical distances by row order.
  bins=pd.qcut(g[metric],q=4,labels=False,duplicates='drop')
  for binid,h in g.groupby(bins):
   groups.append(dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,group=int(binid)+1,directions=len(h),structures=h.structure_id.nunique(),distance_min=h[metric].min(),distance_max=h[metric].max(),long_R_geomean=np.exp(np.log(h.R).mean()),R_ratio_geomean=np.exp(np.log(h.R_ratio).mean()),R_ratio_median=h.R_ratio.median(),short_R_geomean=np.exp(np.log(h.short_R).mean()),long_DTR_geomean=np.exp(np.log(h.DTR).mean())))
corr=pd.DataFrame(correlations);corr.to_csv(OUT/'correlation.csv',index=False);pd.DataFrame(details).to_csv(OUT/'within-structure-correlations.csv',index=False);grp=pd.DataFrame(groups);grp.to_csv(OUT/'groups.csv',index=False)
summaries=[]
for (mat,proto,metric,target,scope),g in corr.groupby(['material','protocol','metric','target','scope']):
 bs=np.stack([boot_store[mat,proto,r.basis,int(r.seed),metric,target,scope] for r in g.itertuples()]);valid=np.isfinite(bs).any(axis=0);bmed=np.nanmedian(bs[:,valid],axis=0) if valid.any() else np.array([]);lo,hi=np.quantile(bmed,[.025,.975]) if len(bmed) else [np.nan,np.nan]
 summaries.append(dict(material=mat,protocol=proto,metric=metric,target=target,scope=scope,median_rho=g.rho.median(),positive=int((g.rho>0).sum()),negative=int((g.rho<0).sum()),undefined=int(g.rho.isna().sum()),pairs=len(g),CI95_low=lo,CI95_high=hi))
summary=pd.DataFrame(summaries);summary.to_csv(OUT/'correlation-summary.csv',index=False)
# Paired response equality: DTR ratio / R ratio = 1 / S ratio up to epsilon.
rr=data[data.stage=='long'];response=rr.groupby(['material','protocol']).agg(S_ratio_min=('S_ratio','min'),S_ratio_median=('S_ratio','median'),S_ratio_max=('S_ratio','max')).reset_index();response['max_ratio_identity_relative_error']=[np.max(np.abs((h.DTR_ratio/h.R_ratio)*h.S_ratio-1)) for _,h in rr.groupby(['material','protocol'])];response.to_csv(OUT/'response-pair-check.csv',index=False)
# Protect all manifests/splits/inputs actually consumed; duplicated model inputs are
# validated separately for eight-point protocols (manifest may share the same archive).
for mat,proto in [('CrI3','x64in'),('NiBr2','fp64')]:
 folder='se-taylor-v1-fp64-x64in' if proto=='x64in' else 'se-taylor-v1-fp64'
 for run in data[(data.material==mat)&(data.protocol==proto)].model.unique():
  # Map common pair name back to source result directory.
  candidates=list((ROOT/f'results/{mat}/{folder}').glob('*/manifest.json'))
  model=next(m for m in models if m['model']==run);stage=model['stage'];basis=model['basis']
  mp=next(p for p in candidates if runbasis(p.parent.name)==basis and ('long' if p.parent.name.endswith('-long') else 'short')==stage)
  m=read(mp)
  for profile in ['zero','perturbations']:
   z,stateidx=profile_archive(m,profile,mat)
   with z:
    for i,r in enumerate(m['profiles'][profile]['records']):
     if profile=='zero' or r['direction'] in ['tangent_1','tangent_2']:assert digest(arr(z,stateidx[r['state_id']],'magmom'))==r['magmom_sha256']
checkpoint()
after={p:sha(p) for p in protected};unchanged=all(after[p]==h for p,h in protected.items());save('preservation-check.json',dict(status='complete',all_unchanged=unchanged,before=protected,after=after,checks=checks,protected_files=len(protected)));assert unchanged
print('DONE all sources unchanged',len(protected),flush=True)
