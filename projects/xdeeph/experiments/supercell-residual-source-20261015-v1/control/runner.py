import os,sys,json,runpy,inspect,re
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(os.environ['TMPDIR'])/'mpl')
import numpy as np
os.environ['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS']='0'
os.environ['JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES']='0'
import jax,jax.numpy as jnp
from flax import nnx
from types import SimpleNamespace
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
config,receipt,optfile=map(Path,sys.argv[1:]);opt=json.loads(optfile.read_text());scratch=Path(opt['capture']);scratch.mkdir(exist_ok=True)
original_jit=jax.jit; original_merge=nnx.merge; metadata=[];batchnum=0
expected_magmoms={}
if config.parent.name.startswith('C16-'):
 import tomllib
 cfg=tomllib.loads(config.read_text());graph=next((Path(cfg['data']['inputs_dir'])/'graph').glob('*.npz'))
 with np.load(graph,allow_pickle=True) as z:
  for i,sid in enumerate(z['__info__:all_structure_id']):expected_magmoms[str(sid)]=z[f'{i}:magmom']


def leaves(x):
 out=[]
 def walk(v,p):
  if hasattr(v,'array'):walk(v.array,p+'.array')
  elif hasattr(v,'shape') and hasattr(v,'dtype'):out.append((p,v))
  elif isinstance(v,dict):
   for k,w in v.items():walk(w,p+'/'+str(k))
  elif isinstance(v,(list,tuple)):
   for i,w in enumerate(v):walk(w,p+'/'+str(i))
 walk(x,'');return out

def attrs(m):
 out={}
 for k,v in vars(m).items():
  if k.startswith('_') or isinstance(v,(nnx.Module,nnx.Param)):continue
  if isinstance(v,nnx.Variable):
   vv=v.value;out[k]=dict(variable_type=type(v).__name__,shape=list(getattr(vv,'shape',())),dtype=str(getattr(vv,'dtype',type(vv).__name__)));continue
  if hasattr(v,'shape') and hasattr(v,'dtype'):
   out[k]=dict(shape=list(v.shape),dtype=str(v.dtype));continue
  if isinstance(v,(str,int,float,bool,type(None))):out[k]=v
  elif not leaves(v):out[k]=str(v)
 return out
class Tap:
 def __init__(self,fn,kw):self.fn=fn;self.kw=kw
 def __call__(self,g,s,b):
  global batchnum
  bn=batchnum;batchnum+=1
  np.savez(scratch/f'batch-{bn}.npz',**{k:np.asarray(v) for k,v in b.items() if hasattr(v,'shape') and (k not in ['label','mask','overlap','shape_mask'])})
  preview=original_merge(g,s);(Path(__file__).parent/(config.parent.name+'-model-inventory.json')).write_text(json.dumps([dict(path='/'.join(map(str,p)),class_name=type(m).__name__,attributes=attrs(m),signature=str(inspect.signature(type(m).__call__)),has_learnable_parameters=bool(nnx.state(m,nnx.Param).flat_state())) for p,m in nnx.iter_modules(preview)],indent=2));classes={type(m) for p,m in nnx.iter_modules(preview) if not opt.get('norms_only') or type(m).__name__=='TRLayerNorm' or (opt.get('fix_embedding') and type(m).__name__=='SO3NodeEmbedding')};del preview
  records=[]; paths={};counter=[0];originals={c:c.__call__ for c in classes}
  def merge(*a,**kw):
   model=original_merge(*a,**kw)
   try:
    for p,m in nnx.iter_modules(model):paths[id(m)]='/'.join(map(str,p))
   except Exception:pass
   return model
  def wrap(method):
   def call(m,*a,**kw):
    idx=counter[0];counter[0]+=1;path=paths.get(id(m),'unresolved');ins=leaves((a,kw));name=type(m).__name__
    row=dict(order=idx,path=path,class_name=name,signature=str(inspect.signature(method)),attributes=attrs(m),has_learnable_parameters=bool(nnx.state(m,nnx.Param).flat_state()),inputs=[dict(leaf=k,shape=list(v.shape),dtype=str(v.dtype)) for k,v in ins])
    y=method(m,*a,**kw)
    if opt.get('fix_embedding') and name=='SO3NodeEmbedding' and isinstance(y,(list,tuple)) and y and y[0].shape[0]==b['x'].shape[0]:
     c_embed=jnp.sum(b['global_batch']>=0)/27
     if b['x'].shape[0]!=29:y=[jnp.where((b['global_batch']<0).reshape((-1,)+(1,)*(v.ndim-1)),v/c_embed,v) for v in y]
    if name=='TRLayerNorm' and opt.get('corrected',True):
     n=ins[0][1].shape[0];c=n/1053
     if c!=1:
      if opt.get('fix_padding'):
       groups={p:[] for p in 'EO'};off=0
       for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',str(m.irreps)):
        dim=2*int(l)+1;width=int(mul)*dim;groups[p].append((off,off+width,dim));off+=width
       N=b['x'].shape[0];real=(b['global_edges_batch'][b['edge_sort_index']][:-N]>=0);c_real=jnp.sum(real)/1026;factors=jnp.ones((off,));arr=ins[0][1]
       for sector,chunks in groups.items():
        q=sum(jnp.sum(arr[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in chunks)/len(chunks);total=jnp.sum(q);target=jnp.sum(jnp.where(real,q,0))/c_real+opt['padding_reference'][path][sector]
        factor=jnp.sqrt(total/target)
        for lo,hi,dim in chunks:factors=factors.at[lo:hi].set(factor)
       y=y*factors
      else:y=y*jnp.sqrt(c)
    outs=leaves(y);row['outputs']=[dict(leaf=k,shape=list(v.shape),dtype=str(v.dtype)) for k,v in outs];records.append(row)
    selected=[v for k,v in outs]
    if name=='TRLayerNorm':selected += [ins[0][1]]
    def dump(*vals):
     for j,v in enumerate(vals):np.save(scratch/f'{bn}-{idx}-{j}.npy',np.asarray(v))
    if selected:jax.debug.callback(dump,*selected,ordered=True)
    return y
   return call
  def forward(g,s,b):
   nnx.merge=merge
   for c,f in originals.items():c.__call__=wrap(f)
   try:return self.fn(g,s,b)
   finally:
    nnx.merge=original_merge
    for c,f in originals.items():c.__call__=f
  result=original_jit(forward,**self.kw)(g,s,b);jax.block_until_ready(result)
  found=[]
  for sid,ex in expected_magmoms.items():
   mag=np.asarray(b['magmom']);n=len(ex)
   for start in range(len(mag)-n+1):
    if np.array_equal(mag[start:start+n],ex):found.append(dict(structure_id=sid,start=start,nodes=n))
  found.sort(key=lambda r:r['start'])
  metadata.append(dict(batch=bn,actual_structures=found,batch_shapes={k:list(v.shape) for k,v in b.items() if hasattr(v,'shape')},node_structure_counts={str(int(k)):int(v) for k,v in zip(*np.unique(np.asarray(b['global_batch']),return_counts=True))},edge_structure_counts={str(int(k)):int(v) for k,v in zip(*np.unique(np.asarray(b['global_edges_batch']),return_counts=True))},classes=sorted(c.__name__ for c in classes),calls=sorted(records,key=lambda r:r['order'])))
  (scratch/'modules.json').write_text(json.dumps(metadata,indent=2));(Path(__file__).parent/(config.parent.name+'-modules.json')).write_text(json.dumps(metadata,indent=2));return result

def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 if getattr(fn,'__name__','')=='_predict':return Tap(fn,kw)
 return original_jit(fn,*a,**kw)
if opt.get('capture_enabled',True):jax.jit=jit
sys.argv=['deeph','infer',str(config)]
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:receipt.write_text(json.dumps(dict(devices=[str(x) for x in jax.devices()],x64=jax.config.jax_enable_x64)))
