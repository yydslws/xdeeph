"""Original prediction and postprocessing, public NNX normalization interception only."""
import os,sys,json,runpy,re,time
from pathlib import Path
sys.path.insert(0,'/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps')
import numpy as np
import jax,jax.numpy as jnp
from flax import nnx
from types import SimpleNamespace
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
D=Path(sys.argv[1]);opt=json.loads((D/'options.json').read_text());mode=opt['mode'];calls=[];original_jit=jax.jit;original_merge=nnx.merge

def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sectors(spec):
 out={p:[] for p in 'EO'};offset=0
 for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',spec):
  dim=2*int(l)+1;width=int(mul)*dim;out[p].append((offset,offset+width,dim));offset+=width
 assert offset>0 and all(out.values()),spec
 return out,offset
class Tap:
 def __init__(self,fn,kw):self.fn=fn;self.kw=kw;self.kernels={};self.plain=original_jit(fn,**kw)
 def __call__(self,g,s,b):
  preview=original_merge(g,s);inventory=[dict(path='/'.join(map(str,p)),irreps=str(m.irreps)) for p,m in nnx.iter_modules(preview) if type(m).__name__=='TRLayerNorm'];classes={type(m) for p,m in nnx.iter_modules(preview) if type(m).__name__=='TRLayerNorm'};del preview
  save(D/'inventory.json',inventory);assert inventory,'No TRLayerNorm'
  gb=np.asarray(b['global_batch']);actual=np.unique(gb[gb>=0]).astype(int).tolist();expected=opt['batches'][len(calls)];assert actual==sorted(expected),(actual,expected)
  row=dict(batch=len(calls),indices=actual,structure_ids=[opt['ids'][i] for i in actual],layers=[])
  np.savez(D/('tensor-batch-'+str(len(calls))+'.npz'),**{k:np.asarray(v) for k,v in b.items() if hasattr(v,'shape') and k in ['x','global_batch','global_edges_batch','edge_sort_index','edge_index','edge_attr']})
  if mode=='normal':result=self.plain(g,s,b)
  else:
   paths={};traced=[]
   def merge(*a,**kw):
    model=original_merge(*a,**kw)
    for p,m in nnx.iter_modules(model):paths[id(m)]='/'.join(map(str,p))
    return model
   def forward(g,s,b):
    captures=[];originals={c:c.__call__ for c in classes}
    def wrap(method):
     def called(m,*a,**kw):
      path=paths[id(m)];x=a[0];arr=x.array if hasattr(x,'array') else x;y=method(m,*a,**kw);groups,width=sectors(str(m.irreps));N=b['x'].shape[0];labels=b['global_edges_batch'][b['edge_sort_index']][:-N];real=labels>=0;assert len(real)==arr.shape[0]
      present=jnp.bincount(jnp.where(b['global_batch']>=0,b['global_batch'],len(opt['ids'])),length=len(opt['ids'])+1)[:-1]>0
      base_edges=jnp.sum(jnp.asarray(opt['base_edges'])*present)/jnp.sum(present)
      c_real=jnp.sum(real)/base_edges
      factors=jnp.ones((width,));stats=[]
      for sector,chunks in groups.items():
       q=sum(jnp.sum(arr[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in chunks)/len(chunks);qr=jnp.sum(jnp.where(real,q,0));qp=jnp.sum(jnp.where(real,0,q));total=jnp.sum(q)
       if mode=='identity':target=qr+qp
       elif mode=='supercell':target=qr/c_real+jnp.sum(jnp.asarray(opt['reference'][path][sector])*present)/jnp.sum(present)
       elif mode=='legacy':target=total/(arr.shape[0]/1053)
       elif mode=='c2':target=qr+3*opt['reference'][path][sector]['Qbar_ref']+opt['reference'][path][sector]['Qpad_ref']
       else:target=total
       per=jnp.bincount(jnp.where(real,labels,len(opt['ids'])),weights=q,length=len(opt['ids'])+1)[:-1]
       stats.append(jnp.concatenate([jnp.stack([qr,qp,jnp.sum(real),jnp.sum(~real),c_real]),per]));factor=jnp.sqrt(total/target)
       for lo,hi,dim in chunks:factors=factors.at[lo:hi].set(factor)
      if mode not in ['observe']:y=y*factors
      bn=len(calls);slot=len(traced)
      def dump(inp,out):
       np.save(D/f'tensor-{bn}-{slot}-input.npy',np.asarray(inp));np.save(D/f'tensor-{bn}-{slot}-output.npy',np.asarray(out))
      jax.debug.callback(dump,arr,y.array if hasattr(y,'array') else y,ordered=True)
      captures.append(jnp.stack(stats));traced.append(path);return y
     return called
    nnx.merge=merge
    for c,f in originals.items():c.__call__=wrap(f)
    try:result=self.fn(g,s,b)
    finally:
     nnx.merge=original_merge
     for c,f in originals.items():c.__call__=f
    return result,tuple(captures)
   key=(len(calls),tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape')))
   if key not in self.kernels:
    compiled=original_jit(forward,**self.kw);result,values=compiled(g,s,b);assert len(set(traced))==len(inventory)==len(values);self.kernels[key]=(compiled,list(traced))
   else:
    compiled,traced=self.kernels[key];result,values=compiled(g,s,b)
   row['layers']=[dict(path=p,sectors={sec:dict(Qreal=float(v[0]),Qpad=float(v[1]),real_rows=int(v[2]),padding_rows=int(v[3]),c_real=float(v[4]),per_structure_Qreal=[] if opt.get('global_stats_only') else v[5:].tolist()) for sec,v in zip('EO',np.asarray(val))}) for p,val in zip(traced,values)]
  jax.block_until_ready(result);calls.append(row)
  if len(calls)%32==0 or len(calls)==len(opt['batches']):save(D/'actual-batches.json',calls)
  return result

def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 if getattr(fn,'__name__','')=='_predict':return Tap(fn,kw)
 return original_jit(fn,*a,**kw)
jax.jit=jit
# Same controlled-order sampler hook as the specified old bs4 test.
import deepx.XuSgpnNlJomLoCLIz.XzE5Acj05r8nDeilB.X5ZSKywwCHX13hEsj as pipeline
original_get=pipeline.get_inferencer
def ordered_get(*a,**kw):
 obj=original_get(*a,**kw);sampler=obj.infer_loader.batch_sampler;sampler.get_indices=lambda:iter([np.asarray(x,dtype=np.int64) for x in opt['batches']]);return obj
pipeline.get_inferencer=ordered_get
start=time.time();success=False
try:
 sys.argv=['deeph','infer',str(D/'config.toml')]
 try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
 except SystemExit as e:
  if e.code not in (0,None):raise
 assert len(calls)==len(opt['batches']);success=True
finally:save(D/'runtime.json',dict(success=success,devices=[str(x) for x in jax.devices()],x64=bool(jax.config.jax_enable_x64),seconds=time.time()-start,mode=mode,original_postprocessing=True))
