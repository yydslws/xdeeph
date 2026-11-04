import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
import json,inspect,importlib,types,time,traceback
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np
from flax import nnx
m=importlib.import_module('deepx.XGFR5YNh7Y99TJb9M.Xf0uREfIMVmItoNmu.XreQDkqzeA2k8s1Zr');out={}
class Dummy(nnx.Module):
 def __call__(self,data):return data['prediction']
g,s=nnx.split(Dummy());data={'prediction':jnp.array([[1+0j,2],[3,4]]),'label':jnp.zeros((2,2),dtype=jnp.complex128),'mask':jnp.array([[True,True],[False,False]])}
f=m._build_eval_loss(m.LossConfig(loss_type='mae',spinful=True),symmetrize=False)
try:out['eval_result']=str(f(g,s,data))
except Exception:out['eval_error']=traceback.format_exc()
tracker=m.TrainLossTracker();out['tracker_attributes']={k:str(v) for k,v in vars(tracker).items()};out['val_tracker_attributes']={k:str(v) for k,v in vars(tracker.val).items()};out['val_tracker_methods']={k:str(inspect.signature(getattr(type(tracker.val),k))) for k in dir(type(tracker.val)) if not k.startswith('__') and callable(getattr(type(tracker.val),k))};out['tracker_methods']={k:str(inspect.signature(getattr(type(tracker),k))) for k in dir(type(tracker)) if not k.startswith('__') and callable(getattr(type(tracker),k))}
obj=object.__new__(m.Trainer);obj.show_bar=False;obj.epoch=0;obj.val_size=2;data2=dict(data,prediction=jnp.array([[10+0j,0],[0,0]]),mask=jnp.array([[True,False],[False,False]]));obj.val_loader=[dict(data=data,jit_size=(2,2)),dict(data=data2,jit_size=(2,2))];obj.loss_tracker=tracker
class Logger:
 def __getattr__(self,k):return lambda *a,**kw:None
obj.epoch_time_spend=0.;obj.model=Dummy();obj._val_loss_fn_map={(2,2):f};obj.logger=Logger();obj._logging_step_loss=lambda *a,**k:None;obj._logging_step_data_size=lambda *a,**k:None
try:m.Trainer._epoch_validate(obj);out['epoch_result']=str(vars(tracker.val));out['mean']=float(tracker.val.get())
except Exception:out['epoch_error']=traceback.format_exc()
Path(__file__).with_name('aggregation-api-probe.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

try:
 obj.loss_config=m.LossConfig(loss_type='mae',spinful=True,standardize_gauge=False)
 calls=[];returned={};old=m._build_eval_loss
 def record(*args,**kwargs):
  calls.append(dict(args=[repr(x) for x in args],kwargs={k:repr(v) for k,v in kwargs.items()}));result=old(*args,**kwargs);returned[id(result)]=kwargs.get('symmetrize',False);return result
 m._build_eval_loss=record
 m.Trainer._def_loss_fn(obj);out['definition_eval_calls']=calls;out['assigned_eval_functions']={k:returned[id(v)] for k,v in vars(obj).items() if id(v) in returned}
except Exception:out['definition_error']=traceback.format_exc()
Path(__file__).with_name('aggregation-api-probe.json').write_text(json.dumps(out,indent=2)+'\n');print('FINAL',out)
