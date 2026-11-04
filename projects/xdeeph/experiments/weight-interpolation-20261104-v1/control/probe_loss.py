import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
import json,inspect,importlib
from pathlib import Path
import jax.numpy as jnp
m=importlib.import_module('deepx.XGFR5YNh7Y99TJb9M.Xf0uREfIMVmItoNmu.XreQDkqzeA2k8s1Zr');out={}
lc=m.LossConfig(loss_type='mae',spinful=True,standardize_gauge=False)
f=m._build_eval_loss(lc,symmetrize=False);out['eval_signature']=str(inspect.signature(f));out['loss_config']=repr(lc)
for dt in [jnp.complex64,jnp.complex128]:
 for x in [0.,1e-8,1e-7,1e-6,1e-5,.01]:
  a=jnp.array([[x+0j]],dtype=dt);data={'label':jnp.zeros_like(a),'mask':jnp.ones(a.shape,dtype=bool),'shape_mask':jnp.ones(a.shape,dtype=bool)}
  try:r=m.supervised_loss(a,data,'mae',spinful=True,standardize_gauge=False);out[f'{dt}:{x}']=str(r)
  except Exception as e:out[f'{dt}:{x}']=repr(e)
Path(__file__).with_name('native-loss-probe.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
