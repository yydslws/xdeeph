from pathlib import Path
import sys,json,inspect,runpy,os
import numpy as np
import jax
from flax import nnx
OUT=Path(__file__).resolve().parent;directory=Path(sys.argv[1]);original_jit=jax.jit
class Tap:
    def __init__(self,fn,kwargs):self.fn=fn;self.kwargs=kwargs
    def __call__(self,graphdef,state,batch):
        arrays={k:np.asarray(v) for k,v in batch.items() if hasattr(v,'shape')}
        np.savez(directory/'batch.npz',**arrays)
        order=[]
        def forward(g,s,b):
            model=nnx.merge(g,s)
            paths={id(v):'/'.join(str(x) for x in p) for p,v in nnx.iter_modules(model)}
            # Linen's keyword is unavailable on this NNX model. NNX capture is
            # the installed Flax equivalent and needs no model source access.
            try:model(b,capture_intermediates=True)
            except TypeError as e:(directory/'linen-api.json').write_text(json.dumps({'capture_intermediates':repr(e),'equivalent':'nnx.capture(..., nnx.Intermediate, method_outputs=nnx.Intermediate)'}))
            original_sow=nnx.Module.sow
            def sow(self,var_type,name,value,*args,**kw):
                order.append({'path':paths.get(id(self),'?'),'method':name,'sequence':len(order)})
                return original_sow(self,var_type,name,value,*args,**kw)
            nnx.Module.sow=sow
            originals={}
            # Auto method capture mishandles a static attention method in this
            # installed Flax version; capture only normal module __call__s.
            for _,module in nnx.iter_modules(model):
                cls=type(module)
                if cls in originals or '__call__' not in cls.__dict__:continue
                method=cls.__dict__['__call__']
                if isinstance(method,(staticmethod,classmethod)):continue
                originals[cls]=method
                def wrap(method):
                    def called(self,*args,**kw):
                        result=method(self,*args,**kw)
                        self.sow(nnx.Intermediate,'__call__',result)
                        return result
                    return called
                cls.__call__=wrap(method)
            try:
                result,intermediates=nnx.capture(model,nnx.Intermediate)(b)
            finally:
                nnx.Module.sow=original_sow
                for cls,method in originals.items():cls.__call__=method
            return result,intermediates
        try:
            result,inter=original_jit(forward,**self.kwargs)(graphdef,state,batch)
            leaves,tree=jax.tree_util.tree_flatten_with_path(inter)
            records=[]
            for i,(path,v) in enumerate(leaves):
                if hasattr(v,'shape'):
                    a=np.asarray(v);p=directory/f'leaf-{i:05d}.npy';np.save(p,a)
                    records.append({'index':i,'path':[str(getattr(x,'key',getattr(x,'name',getattr(x,'idx',x)))) for x in path],'shape':list(a.shape),'dtype':str(a.dtype),'file':str(p)})
            (directory/'capture.json').write_text(json.dumps({'records':records,'order':order,'tree':str(tree),'jax_enable_x64':bool(jax.config.jax_enable_x64)},indent=2))
            np.save(directory/'output.npy',np.asarray(result))
            return result
        except Exception as e:
            (directory/'capture-error.json').write_text(json.dumps({'error':repr(e),'encrypted_source_inspection':False}))
            raise
def jit(fn=None,*a,**kw):
    if fn is None:return lambda f:jit(f,*a,**kw)
    if getattr(fn,'__name__','')=='_predict':return Tap(fn,kw)
    return original_jit(fn,*a,**kw)
jax.jit=jit
sys.argv=['deeph','infer',str(directory/'config.toml')]
runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
