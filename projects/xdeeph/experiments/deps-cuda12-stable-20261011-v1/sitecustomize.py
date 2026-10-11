import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'cache-helper'))
if os.environ.get('JAX_COMPILATION_CACHE_DIR'):
 import jax
 from jax._src import compilation_cache as cc
 target=os.environ['JAX_COMPILATION_CACHE_DIR'];old=type(jax.config).update
 def update(self,name,value):
  if name=='jax_compilation_cache_dir':value=target
  if name=='jax_compilation_cache_max_size':value=8*2**30
  if name=='jax_persistent_cache_enable_xla_caches':value='none'
  return old(self,name,value)
 type(jax.config).update=update
 def setdir(_):jax.config.update('jax_compilation_cache_dir',target)
 cc.set_cache_dir=setdir
 try:
  from jax.experimental.compilation_cache import compilation_cache as ecc
  ecc.set_cache_dir=setdir
 except ImportError:pass
 jax.config.update('jax_compilation_cache_max_size',8*2**30)
 # Older JAX's cache lock implementation needs concrete pathlib on this FS.
 from types import SimpleNamespace
 import jax._src.lru_cache as lc
 lc.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
