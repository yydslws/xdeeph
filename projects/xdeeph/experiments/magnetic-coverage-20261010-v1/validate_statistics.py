"""Targeted numerical verification of bootstrap rank and covariance code."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import json
out=Path(__file__).resolve().parent
s=(out/'analysis.py').read_text();chunk=s[s.index('def rho('):s.index('metrics=[')];exec(chunk.replace('rankdata(', '__import__("scipy").stats.rankdata('))
x=np.array([1.,2.,2.,3.,4.,4.,4.,5.]);y=np.array([5.,4.,4.,1.,2.,3.,2.,1.]);codes=np.repeat(np.arange(4),2)
c=np.random.default_rng(20261012).multinomial(4,np.full(4,.25),size=100);w=c[:,codes].astype(float)
a=wcorr(wranks(x,w),wranks(y,w),w);b=[]
for cc in c:
 idx=np.concatenate([np.flatnonzero(codes==j).repeat(cc[j]) for j in range(4)]);b.append(spearmanr(x[idx],y[idx]).statistic)
err=float(np.nanmax(np.abs(a-np.array(b))));assert err<1e-12
(out/'statistics-validation.json').write_text(json.dumps(dict(weighted_spearman_vs_explicit_cluster_resampling_max_abs_error=err,replicates=100,tied_inputs=True),indent=2)+'\n')
print('verified',err)
