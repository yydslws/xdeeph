"""CPU native inference; optional padding correction; scalar norm receipts only."""
import os,sys,json,runpy,re
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(Path(os.environ['TMPDIR'])/'mpl'))
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from types import SimpleNamespace
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
config,receipt,optfile=map(Path,sys.argv[1:]);opt=json.loads(optfile.read_text());records=[]
origjit=jax.jit;origmerge=nnx.merge
class Tap:
 def __init__(self,fn,kw):self.fn=fn;self.kw=kw;self.kernels={}
 def __call__(self,g,s,b):
  preview=origmerge(g,s);norms=[(p,m) for p,m in nnx.iter_modules(preview) if type(m).__name__=='TRLayerNorm'];classes={type(m) for p,m in norms};paths=['/'.join(map(str,p)) for p,m in norms];specs=[str(m.irreps) for p,m in norms];del preview
  key=tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape'))
  if key not in self.kernels:
   traced=[]
   def forward(g,s,b):
    captures=[];counter=[0];originals={c:c.__call__ for c in classes}
    def wrap(fn):
     def call(m,x,*a,**kw):
      idx=counter[0];counter[0]+=1;path=paths[idx];assert 'nn_mag_tail' in path,path
      arr=x.array if hasattr(x,'array') else x;y=fn(m,x,*a,**kw);groups={p:[] for p in 'EO'};off=0
      for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',specs[idx]):
       dim=2*int(l)+1;width=int(mul)*dim;groups[p].append((off,off+width,dim));off+=width
      N=b['x'].shape[0];real=b['global_edges_batch'][b['edge_sort_index']][:-N]>=0;n=jnp.sum(real);c=n/1026;factors=jnp.ones((off,))
      for sector,ch in groups.items():
       q=sum(jnp.sum(arr[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in ch)/len(ch);qr=jnp.sum(jnp.where(real,q,0));qp=jnp.sum(jnp.where(real,0,q));total=jnp.sum(q);target=total
       if opt.get('corrected') and arr.shape[0]!=1053:
        target=qr/c+opt['padding_reference'][path][sector];factor=jnp.sqrt(total/target)
        for lo,hi,dim in ch:factors=factors.at[lo:hi].set(factor)
       captures.append(jnp.stack([qr,qp,n,total/arr.shape[0],target]));traced.append(dict(path=path,sector=sector,rows=arr.shape[0]))
      return y*factors if opt.get('corrected') and arr.shape[0]!=1053 else y
     return call
    for c,fn in originals.items():c.__call__=wrap(fn)
    try:result=self.fn(g,s,b)
    finally:
     for c,fn in originals.items():c.__call__=fn
    return result,tuple(captures)
   compiled=origjit(forward,**self.kw);y,stats=compiled(g,s,b);self.kernels[key]=(compiled,traced)
  else:
   compiled,traced=self.kernels[key];y,stats=compiled(g,s,b)
  jax.block_until_ready(y);assert len(stats)==len(traced)==6
  records.append([{**r,'Qreal':float(v[0]),'Qpad':float(v[1]),'real_rows':int(v[2]),'S_per_row':float(v[3]),'effective_reference_S_per_row':float(v[4])/1053} for r,v in zip(traced,stats)])
  return y

def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 return Tap(fn,kw) if getattr(fn,'__name__','')=='_predict' else origjit(fn,*a,**kw)
if opt.get('observe',True):jax.jit=jit
sys.argv=['deeph','infer',str(config)]
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:receipt.write_text(json.dumps(dict(devices=[str(v) for v in jax.devices()],x64=jax.config.jax_enable_x64,norms=records),indent=2))
