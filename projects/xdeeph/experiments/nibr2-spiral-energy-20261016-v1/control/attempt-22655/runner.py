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
 def __init__(self,fn,kw):self.fn=fn;self.kw=kw
 def __call__(self,g,s,b):
  model=origmerge(g,s);classes={type(m) for p,m in nnx.iter_modules(model) if type(m).__name__=='TRLayerNorm'};del model
  paths={};originals={c:c.__call__ for c in classes};batch=len(records);records.append([])
  def merge(*a,**kw):
   m=origmerge(*a,**kw)
   for p,v in nnx.iter_modules(m):paths[id(v)]='/'.join(map(str,p))
   return m
  def wrap(fn):
   def call(m,x,*a,**kw):
    y=fn(m,x,*a,**kw);path=paths.get(id(m),'unresolved');assert 'nn_mag_tail' in path,path
    groups={p:[] for p in 'EO'};off=0
    for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',str(m.irreps)):
     dim=2*int(l)+1;width=int(mul)*dim;groups[p].append((off,off+width,dim));off+=width
    N=b['x'].shape[0];real=b['global_edges_batch'][b['edge_sort_index']][:-N]>=0;c=jnp.sum(real)/1026;factors=jnp.ones((off,))
    for sector,ch in groups.items():
     q=sum(jnp.sum(x[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in ch)/len(ch);qr=jnp.sum(jnp.where(real,q,0));qp=jnp.sum(jnp.where(real,0,q));total=jnp.sum(q)
     if opt.get('corrected') and x.shape[0]!=1053:
      target=qr/c+opt['padding_reference'][path][sector];factor=jnp.sqrt(total/target)
      for lo,hi,dim in ch:factors=factors.at[lo:hi].set(factor)
     def dump(qr,qp,n,total,sector=sector,path=path,rows=x.shape[0]):records[batch].append(dict(path=path,sector=sector,Qreal=float(qr),Qpad=float(qp),real_rows=int(n),rows=rows,S_per_row=float(total)/rows))
     jax.debug.callback(dump,qr,qp,jnp.sum(real),total,ordered=True)
    return y*factors if opt.get('corrected') and x.shape[0]!=1053 else y
   return call
  def forward(g,s,b):
   nnx.merge=merge
   for c,fn in originals.items():c.__call__=wrap(fn)
   try:return self.fn(g,s,b)
   finally:
    nnx.merge=origmerge
    for c,fn in originals.items():c.__call__=fn
  y=origjit(forward,**self.kw)(g,s,b);jax.block_until_ready(y);return y

def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 return Tap(fn,kw) if getattr(fn,'__name__','')=='_predict' else origjit(fn,*a,**kw)
if opt.get('observe',True):jax.jit=jit
sys.argv=['deeph','infer',str(config)]
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:receipt.write_text(json.dumps(dict(devices=[str(v) for v in jax.devices()],x64=jax.config.jax_enable_x64,norms=records),indent=2))
