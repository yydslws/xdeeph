"""Independent checks of key rankings, fractions and input preservation."""
import os,sys,json,csv,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(OUT/'deps'))
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
f=pd.read_csv(ROOT/'results/summaries/se-taylor-wide-v1/directions.csv',dtype={'structure_id':str})
c=pd.read_csv(OUT/'CrI3-correlations.csv');errors=[]
for r in c[(c.kind.isin(['R_cross_seed','S_cross_seed']))&(c.scope=='pooled')].itertuples():
 col='residual_norm' if r.kind=='R_cross_seed' else 'response_norm'
 arrays=[]
 for s in [r.seed_a,r.seed_b]:arrays.append(f[f.model==f'CrI3-{r.basis}-{r.budget}-seed{int(s)}'].sort_values(['structure_id','atom','azimuth_deg'])[col].to_numpy())
 errors.append(abs(spearmanr(*arrays).statistic-r.spearman))
assert max(errors)<1e-12
m=pd.read_csv(OUT/'locality-models.csv');p=pd.read_csv(OUT/'locality-pairs.csv')
for _,g in m.groupby(['dataset','material','run_id','distance']):
 for col in ['edge_share','elements_share','response_energy_share','residual_energy_share']:assert abs(g[col].sum()-1)<1e-10
for _,g in p.groupby(['dataset','material','pair','distance']):assert abs(g.delta_R_squared_share.sum()-1)<1e-10
v=pd.concat([pd.read_csv(OUT/f'{mat}-variance.csv') for mat in ['CrI3','NiBr2']]);ss=v[v.statistic.str.endswith('ss_fraction')].groupby(['material','basis','budget']).value.sum();assert np.allclose(ss,1,rtol=0,atol=1e-12)
pr=json.loads((OUT/'preservation-check.json').read_text());assert pr['status']=='complete' and pr['all_unchanged']
after={}
for path,h in pr['before'].items():
 hash_=hashlib.sha256()
 with open(path,'rb') as fh:
  for b in iter(lambda:fh.read(8*1024**2),b''):hash_.update(b)
 after[path]=hash_.hexdigest();assert after[path]==h,path
pr['after']=after;pr['verified_after_report']=True;(OUT/'preservation-check.json').write_text(json.dumps(pr,indent=2)+'\n')
out=dict(passed=True,independent_scipy_correlations=len(errors),maximum_correlation_error=max(errors),model_fraction_groups=m.groupby(['dataset','material','run_id','distance']).ngroups,pair_fraction_groups=p.groupby(['dataset','material','pair','distance']).ngroups,input_files_unchanged=len(after))
(OUT/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
