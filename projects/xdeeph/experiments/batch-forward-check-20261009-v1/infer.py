import sys, json, inspect, functools, runpy, os, shutil, time, tomllib
from pathlib import Path
import numpy as np
directory=Path(sys.argv[1]); config=directory/'config.toml'
if (directory/'reuse-from.json').exists():
    source=Path(json.loads((directory/'reuse-from.json').read_text())['directory'])
    deadline=time.monotonic()+7200
    while not (source/'runtime.json').exists():
        if time.monotonic()>deadline: raise TimeoutError(source)
        time.sleep(10)
    original_conf=tomllib.loads(config.read_text());source_conf=tomllib.loads((source/'config.toml').read_text())
    source_conf['data']['outputs_dir']=original_conf['data']['outputs_dir']
    assert source_conf==original_conf
    assert len(list((source/'outputs').glob('*/dft/*/hamiltonian_pred.h5')))==4
    shutil.copytree(source/'outputs',directory/'outputs')
    for file in source.iterdir():
        if file.is_file() and file.name!='config.toml': shutil.copy2(file,directory/file.name)
    sys.exit(0)
import jax
original_jit=jax.jit
class PredictTap:
    def __init__(self,compiled):
        self.compiled=compiled
        self.calls=0
    def __getattr__(self,name): return getattr(self.compiled,name)
    def __call__(self,*args,**kwargs):
        if len(args)>2 and isinstance(args[2],dict):
            batch=args[2]
            arrays={k:np.asarray(v) for k,v in batch.items() if hasattr(v,'shape')}
            for k,v in batch.items():
                if isinstance(v,(list,tuple)):
                    arrays.update({f'{k}_{i}':np.asarray(a) for i,a in enumerate(v) if hasattr(a,'shape')})
            np.savez(directory/f'raw-batch-{self.calls:02d}.npz',**arrays)
        result=self.compiled(*args,**kwargs)
        leaves,tree=jax.tree_util.tree_flatten(result)
        arrays={f'leaf_{i}':np.asarray(a) for i,a in enumerate(leaves) if hasattr(a,'shape')}
        np.savez(directory/f'raw-predict-{self.calls:02d}.npz',**arrays)
        (directory/f'raw-predict-{self.calls:02d}.json').write_text(json.dumps({'tree':str(tree),'inputs':describe(args),'kwargs':describe(kwargs),'outputs':describe(result)},indent=2))
        self.calls+=1
        return result
def tapped_jit(fn=None,*args,**kwargs):
    if fn is None: return lambda f:tapped_jit(f,*args,**kwargs)
    compiled=original_jit(fn,*args,**kwargs)
    return PredictTap(compiled) if getattr(fn,'__name__','')=='_predict' else compiled
jax.jit=tapped_jit
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
import deepx.XuSgpnNlJomLoCLIz.XzE5Acj05r8nDeilB.X5ZSKywwCHX13hEsj as pipeline

def describe(obj):
    if hasattr(obj,'shape'): return {'type':type(obj).__name__,'shape':list(obj.shape),'dtype':str(getattr(obj,'dtype',''))}
    if isinstance(obj,dict): return {str(k):describe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [describe(v) for v in obj[:8]]
    return {'type':type(obj).__name__}

original=pipeline.get_inferencer
def get_inferencer(*args,**kwargs):
    obj=original(*args,**kwargs)
    details={'class':type(obj).__module__+'.'+type(obj).__name__, 'attributes':{k:describe(v) for k,v in vars(obj).items()}, 'methods':{k:str(inspect.signature(v)) for k,v in vars(type(obj)).items() if callable(v)}}
    (directory/'inference-object.json').write_text(json.dumps(details,indent=2))
    original_write=obj._write_target_to_disk
    writes=[0]
    def write_target(target,batch_data):
        i=writes[0];writes[0]+=1
        np.savez(directory/f'prewrite-{i:02d}.npz',target=np.asarray(target))
        (directory/f'prewrite-{i:02d}.json').write_text(json.dumps({'target':describe(target),'batch_data':describe(batch_data)},indent=2))
        if isinstance(batch_data,dict):
            np.savez(directory/f'write-batch-{i:02d}.npz',**{k:np.asarray(v) for k,v in batch_data.items() if hasattr(v,'shape')})
        return original_write(target,batch_data)
    obj._write_target_to_disk=write_target
    return obj
pipeline.get_inferencer=get_inferencer
sys.argv=['deeph','infer',str(config)]
try:
    runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
finally:
    import jax
    (directory/'runtime.json').write_text(json.dumps({'jax_enable_x64':bool(jax.config.jax_enable_x64),'jax_version':jax.__version__,'devices':[str(d) for d in jax.devices()],'job_id':os.getenv('SLURM_JOB_ID')},indent=2))
