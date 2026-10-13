# Task-owned runtime hook: native DeepH inference unchanged; reduce each closed
# Hamiltonian synchronously before allowing the next structure to run.
import os,sys,json
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np
import workflow as w
scratch=Path(os.environ['TMPDIR']).resolve();context=w.load(scratch/'stream-context.json');geom=w.energy.geometry(context['graph']) if context['selection']['has_overlap'] else None
original_create=h5py.Group.create_dataset
original_close=h5py.File.close
busy=False;done=set()
def create(group,name,*args,**kwargs):
 data=kwargs.get('data')
 if str(group.file.filename).startswith(str(scratch)+'/outputs/') and data is not None and np.asarray(data).ndim>0 and np.asarray(data).size>128 and 'compression' not in kwargs:kwargs['compression']='lzf'
 return original_create(group,name,*args,**kwargs)
def close(f):
 global busy
 try:path=Path(f.filename);mode=f.mode
 except Exception:return original_close(f)
 original_close(f)
 if not busy and mode!='r' and path.name=='hamiltonian_pred.h5' and path.is_relative_to(scratch/'outputs') and path not in done:
  busy=True
  try:w.extract(path,context,geom);done.add(path)
  finally:busy=False
h5py.Group.create_dataset=create;h5py.File.close=close
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from evaluation.smoothness.noise_source import infer
import argparse
p=argparse.ArgumentParser();p.add_argument('command');p.add_argument('--config',type=Path);p.add_argument('--receipt',type=Path);a=p.parse_args();infer(a.config,a.receipt)
assert len(done)==len(context['angles'])
