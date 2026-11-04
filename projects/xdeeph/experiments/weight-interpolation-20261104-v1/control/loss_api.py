"""Inspect public Python interfaces only; no decryption or disassembly."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
import importlib,inspect,json,sys
from pathlib import Path
C=Path(__file__).resolve().parent
mod=importlib.import_module('deepx.XGFR5YNh7Y99TJb9M.Xf0uREfIMVmItoNmu.XreQDkqzeA2k8s1Zr')
def sig(o):
 try:return str(inspect.signature(o))
 except Exception:return None
out={}
for name,obj in vars(mod).items():
 if inspect.isclass(obj) or inspect.isfunction(obj):
  record=dict(module=getattr(obj,'__module__',''),signature=sig(obj))
  if inspect.isclass(obj):record['classes']=[dict(name=t.__name__,module=t.__module__,methods={k:sig(v) for k,v in vars(t).items() if callable(v)}) for t in obj.__mro__ if t is not object]
  out[name]=record
(C/'public-loss-api.json').write_text(json.dumps(out,indent=2)+'\n')
