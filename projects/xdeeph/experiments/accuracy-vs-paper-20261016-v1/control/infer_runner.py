"""Original CPU fp64 inference; observe batching, never change network or normalization."""
import os,sys,json,runpy,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps')
import numpy as np
import h5py,jax
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
D=Path(sys.argv[1]);opt=json.loads((D/'options.json').read_text());calls=[];original_jit=jax.jit;started=time.time()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
original_create=h5py.Group.create_dataset
def create(group,name,*a,**kw):
 data=kw.get('data')
 if str(group.file.filename).startswith(str(D)+'/outputs/') and data is not None and np.asarray(data).size>128 and 'compression' not in kw:kw['compression']='lzf'
 return original_create(group,name,*a,**kw)
h5py.Group.create_dataset=create
class Tap:
 def __init__(self,fn,kw):self.fn=original_jit(fn,**kw)
 def __call__(self,g,s,b):
  ix=np.unique(np.asarray(b['global_batch']));ix=ix[ix>=0].astype(int).tolist();assert ix==[len(calls)],ix
  begin=time.time();out=self.fn(g,s,b);jax.block_until_ready(out)
  calls.append(dict(index=ix[0],structure_id=opt['ids'][ix[0]],seconds=time.time()-begin,dtypes={k:str(v.dtype) for k,v in b.items() if hasattr(v,'dtype')}));save(D/'actual-batches.json',calls)
  return out
def jit(fn=None,*a,**kw):
 if fn is None:return lambda f:jit(f,*a,**kw)
 return Tap(fn,kw) if getattr(fn,'__name__','')=='_predict' else original_jit(fn,*a,**kw)
jax.jit=jit
import deepx.XuSgpnNlJomLoCLIz.XzE5Acj05r8nDeilB.X5ZSKywwCHX13hEsj as pipeline
old_get=pipeline.get_inferencer
def ordered(*a,**kw):
 obj=old_get(*a,**kw);obj.infer_loader.batch_sampler.get_indices=lambda:iter([np.asarray([i],dtype=np.int64) for i in range(len(opt['ids']))]);return obj
pipeline.get_inferencer=ordered
success=False
try:
 sys.argv=['deeph','infer',str(D/'config.toml')]
 try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
 except SystemExit as e:
  if e.code not in (None,0):raise
 assert len(calls)==len(opt['ids']);success=True
finally:save(D/'runtime.json',dict(success=success,x64=bool(jax.config.jax_enable_x64),devices=[str(x) for x in jax.devices()],seconds=time.time()-started,normalization='unchanged',postprocessing='original target_symmetrize=true'))
