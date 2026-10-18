"""Keep future compilation cache writes inside the owned node-local scratch."""
from response_core import *

_LocalTask=p.LocalTask
class LocalTask(_LocalTask):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  cache=self.scratch/'jax-cache';cache.mkdir()
  p.slim.CACHE=cache
  self.receipt['cache_dir']=str(cache)
  self.receipt['cache_lifecycle']='owned node-local scratch; no shared cache writes'
  save(self.dest/'receipt.json',self.receipt)

p.LocalTask=LocalTask
