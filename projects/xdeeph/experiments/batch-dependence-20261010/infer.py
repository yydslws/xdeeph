import sys,json,inspect,runpy,os,time
from pathlib import Path
import numpy as np
import jax
directory=Path(sys.argv[1])
original_jit=jax.jit
def describe(v):
    if hasattr(v,'shape'):return {'type':type(v).__name__,'shape':list(v.shape),'dtype':str(getattr(v,'dtype',''))}
    if isinstance(v,dict):return {str(k):describe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [describe(x) for x in v]
    return {'type':type(v).__name__}
class Tap:
    def __init__(self,fn,compiled):self.fn=fn;self.compiled=compiled;self.calls=0
    def __getattr__(self,k):return getattr(self.compiled,k)
    def __call__(self,*args,**kw):
        b=args[2];arrays={k:np.asarray(v) for k,v in b.items() if hasattr(v,'shape')}
        for k,v in b.items():
            if isinstance(v,(list,tuple)):arrays.update({f'{k}_{i}':np.asarray(x) for i,x in enumerate(v) if hasattr(x,'shape')})
        np.savez(directory/f'raw-batch-{self.calls:02d}.npz',**arrays)
        from flax import nnx
        model=nnx.merge(args[0],args[1])
        (directory/'model-api.json').write_text(json.dumps({'class':type(model).__module__+'.'+type(model).__name__,'call_signature':str(inspect.signature(model.__call__)),'predict_signature':str(inspect.signature(self.fn)),'modules':[(str(p),type(x).__name__) for p,x in model.iter_modules()]},indent=2))
        r=self.compiled(*args,**kw)
        np.savez(directory/f'raw-predict-{self.calls:02d}.npz',value=np.asarray(r))
        self.calls+=1
        return r
def jit(fn=None,*a,**kw):
    if fn is None:return lambda f:jit(f,*a,**kw)
    c=original_jit(fn,*a,**kw)
    return Tap(fn,c) if getattr(fn,'__name__','')=='_predict' else c
jax.jit=jit
import deepx.XuSgpnNlJomLoCLIz.XzE5Acj05r8nDeilB.X5ZSKywwCHX13hEsj as pipeline
original_get=pipeline.get_inferencer
def get(*a,**kw):
    obj=original_get(*a,**kw)
    sampler=obj.infer_loader.batch_sampler
    if '-pair-' in directory.name or '-reverse-' in directory.name:
        sampler.get_indices=lambda:iter([np.arange(2,dtype=np.int64)])
    evidence={'controlled_input_order':('-pair-' in directory.name or '-reverse-' in directory.name),'loader':{k:describe(v) for k,v in vars(obj.infer_loader).items()},'model_call_signature':str(inspect.signature(obj.infer_model.__call__)),'sampler_attributes':{k:describe(v) for k,v in vars(sampler).items()},'sampler_methods':{k:str(inspect.signature(v)) for k,v in vars(type(sampler)).items() if callable(v)}}
    try:evidence['sample_batches']=list(sampler)
    except Exception as e:evidence['sampling_error']=repr(e)
    (directory/'loader-api.json').write_text(json.dumps(evidence,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else repr(v)))
    original_write=obj._write_target_to_disk
    def write(target,batch):
        np.savez(directory/'prewrite.npz',target=np.asarray(target))
        return original_write(target,batch)
    obj._write_target_to_disk=write
    return obj
pipeline.get_inferencer=get
sys.argv=['deeph','infer',str(directory/'config.toml')]
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:(directory/'runtime.json').write_text(json.dumps({'jax_enable_x64':bool(jax.config.jax_enable_x64),'devices':[str(d) for d in jax.devices()],'calls':1,'finished':time.time()}))
