"""CPU inference; optional public NNX TRLayerNorm call injection, original _predict retained."""
import os,sys,json,runpy,re,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from types import SimpleNamespace
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
config=Path(sys.argv[1]);receipt=Path(sys.argv[2]);option=json.loads(Path(sys.argv[3]).read_text());root=receipt.parent
original_jit=jax.jit
references=option.get('reference_rows',{});calls=[]
def sectors(spec):
 out={p:[] for p in 'EO'};offset=0
 for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',spec):
  width=int(mul)*(2*int(l)+1);out[p].append((offset,offset+width,2*int(l)+1));offset+=width
 return out
class Tap:
 def __init__(self,fn,kw):self.fn=fn;self.kw=kw;self.kernels={}
 def __call__(self,g,s,b):
  preview=nnx.merge(g,s);norms=[(p,m) for p,m in nnx.iter_modules(preview) if type(m).__name__=='TRLayerNorm'];classes={type(m) for p,m in norms};paths=['/'.join(map(str,p)) for p,m in norms];specs=[str(m.irreps) for p,m in norms];del preview
  traced=[]
  def forward(g,s,b):
   captures=[];originals={cls:cls.__call__ for cls in classes};counter=[0]
   def wrap(method):
    def called(module,*a,**kw):
     idx=counter[0];counter[0]+=1;path=paths[idx];x=a[0];arr=x.array if hasattr(x,'array') else x;rows=int(arr.shape[0]);ref=int(references.get(path,rows));c=rows/ref
     y=method(module,*a,**kw)
     values=[]
     for sector,chunks in sectors(specs[idx]).items():
      q=sum(jnp.sum(arr[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in chunks)/len(chunks)
      values.append(jnp.sum(q)/rows)
     captures.append(jnp.stack(values));traced.append(dict(path=path,rows=rows,reference_rows=ref,c=c,input_shape=list(arr.shape),irreps=specs[idx]))
     if option.get('corrected') and c!=1.:y=y*jnp.sqrt(c)
     return y
    return called
   for cls,method in originals.items():cls.__call__=wrap(method)
   try:result=self.fn(g,s,b)
   finally:
    for cls,method in originals.items():cls.__call__=method
   return result,tuple(captures)
  key=tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape'))
  if key in self.kernels:
   compiled,traced=self.kernels[key];result,values=compiled(g,s,b)
  else:
   compiled=original_jit(forward,**self.kw);result,values=compiled(g,s,b);self.kernels[key]=(compiled,traced)
  found=[];mag=np.asarray(b['magmom']) if 'magmom' in b else None
  if mag is not None:
   for sid,expected in option.get('expected_magmoms',{}).items():
    ex=np.asarray(expected,dtype=mag.dtype);n=len(ex)
    if mag.ndim==ex.ndim and mag.shape[1:]==ex.shape[1:]:
     matches=[i for i in range(len(mag)-n+1) if np.array_equal(mag[i:i+n],ex)]
     for i in matches:found.append(dict(structure_id=sid,start=i,nodes=n))
  found.sort(key=lambda r:r['start'])
  # Reuse compiled kernels for equal input shapes; statistics remain dynamic outputs.
  assert len(traced)==len(values)==len(paths),(len(traced),len(values),paths)
  for row,value in zip(traced,values):row['S_per_row']={p:float(v) for p,v in zip('EO',np.asarray(value))}
  calls.append(dict(batch_number=len(calls),actual_structures=found,batch_shapes={k:list(v.shape) for k,v in b.items() if hasattr(v,'shape')},layers=traced))
  (root/'norm-calls.json').write_text(json.dumps(calls,indent=2)+'\n')
  return result
class BatchObserver:
 def __init__(self,fn,kw):self.compiled=original_jit(fn,**kw)
 def __call__(self,g,s,b):
  result=self.compiled(g,s,b);found=[];mag=np.asarray(b['magmom'])
  for sid,expected in option.get('expected_magmoms',{}).items():
   ex=np.asarray(expected,dtype=mag.dtype);n=len(ex)
   if mag.ndim==ex.ndim and mag.shape[1:]==ex.shape[1:]:
    for i in range(len(mag)-n+1):
     if np.array_equal(mag[i:i+n],ex):found.append(dict(structure_id=sid,start=i,nodes=n))
  found.sort(key=lambda r:r['start']);calls.append(dict(batch_number=len(calls),actual_structures=found,batch_shapes={k:list(v.shape) for k,v in b.items() if hasattr(v,'shape')},layers=[]));(root/'norm-calls.json').write_text(json.dumps(calls,indent=2)+'\n');return result
if option.get('inject') or option.get('observe_batch'):
 def jit(fn=None,*a,**kw):
  if fn is None:return lambda f:jit(f,*a,**kw)
  if getattr(fn,'__name__','')=='_predict':return (Tap if option.get('inject') else BatchObserver)(fn,kw)
  return original_jit(fn,*a,**kw)
 jax.jit=jit
sys.argv=['deeph','infer',str(config)]
start=time.time()
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:
 receipt.write_text(json.dumps(dict(jax_enable_x64=bool(jax.config.jax_enable_x64),devices=[str(d) for d in jax.devices()],elapsed_seconds=time.time()-start,inject=option.get('inject'),corrected=option.get('corrected'),preserves_original_predict=True),indent=2)+'\n')
