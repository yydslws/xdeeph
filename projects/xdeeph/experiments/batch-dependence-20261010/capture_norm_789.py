from pathlib import Path
import sys,json,inspect,runpy
import numpy as np
import jax
from flax import nnx,linen as nn
D=Path(sys.argv[1]);original_jit=jax.jit
class Tap:
 def __init__(self,fn,kw): self.fn=fn;self.kw=kw;self.calls=0
 def __call__(self,g,s,b):
  number=self.calls;self.calls+=1
  arrays={k:np.asarray(v) for k,v in b.items() if hasattr(v,'shape')};np.savez(D/f'batch-{number:02d}.npz',**arrays)
  metadata=[];intercept=[]
  preview=nnx.merge(g,s);details=[]
  for i,(path,module) in enumerate((p,m) for p,m in nnx.iter_modules(preview) if type(m).__name__=='TRLayerNorm'):
   attrs={}
   for key,value in vars(module).items():
    if key.startswith('_'):continue
    if hasattr(value,'value'):value=value.value
    if hasattr(value,'shape'):
     file=D/f'parameter-{i}-{key}.npy';np.save(file,np.asarray(value));attrs[key]={'file':str(file),'shape':list(value.shape)}
    else:attrs[key]=repr(value)
   details.append({'path':str(path),'attributes':attrs})
  (D/'norm-attributes.json').write_text(json.dumps(details,indent=2))
  del preview
  def forward(g,s,b):
   model=nnx.merge(g,s);norms=[(p,m) for p,m in nnx.iter_modules(model) if type(m).__name__=='TRLayerNorm'];originals={};captures=[]
   paths={id(m):'/'.join(map(str,p)) for p,m in norms}
   for p,m in norms:
    attrs={}
    for k,v in vars(m).items():
     if k.startswith('_'):continue
     if hasattr(v,'value'):v=v.value
     attrs[k]={'shape':list(v.shape),'dtype':str(v.dtype)} if hasattr(v,'shape') else repr(v)
    metadata.append({'path':paths[id(m)],'signature':str(inspect.signature(m.__call__)),'attributes':attrs})
    cls=type(m)
    if cls in originals:continue
    method=cls.__call__;originals[cls]=method
    def wrap(method):
     def called(self,*a,**kw):
      y=method(self,*a,**kw);captures.append((a,kw,y));return y
     return called
    cls.__call__=wrap(method)
   def hook(next_fun,args,kwargs,context):intercept.append(type(context.module).__name__);return next_fun(*args,**kwargs)
   try:
    with nn.intercept_methods(hook):result=model(b)
   finally:
    for cls,method in originals.items():cls.__call__=method
   return result,captures
  result,captures=original_jit(forward,**self.kw)(g,s,b)
  np.save(D/f'output-{number:02d}.npy',np.asarray(result));records=[]
  for i,cap in enumerate(captures):
   leaves,tree=jax.tree_util.tree_flatten_with_path(cap)
   for j,(p,v) in enumerate(leaves):
    if hasattr(v,'shape'):
     file=D/f'norm-{number:02d}-{i}-{j}.npy';np.save(file,np.asarray(v));records.append({'norm':i,'path':str(p),'file':str(file),'shape':list(v.shape)})
  (D/f'capture-{number:02d}.json').write_text(json.dumps({'metadata':metadata,'records':records,'linen_intercept_calls':intercept,'x64':jax.config.jax_enable_x64},indent=2))
  return result
def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 return Tap(fn,kw) if getattr(fn,'__name__','')=='_predict' else original_jit(fn,*a,**kw)
jax.jit=jit
sys.argv=['deeph','infer',str(D/'config.toml')]
runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
