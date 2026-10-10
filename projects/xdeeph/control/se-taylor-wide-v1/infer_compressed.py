"""Native fp64 inference with lossless LZF storage on task-local scratch."""
import os, sys
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np

scratch=Path(os.environ['TMPDIR']).resolve()
original=h5py.Group.create_dataset
def create_dataset(group,name,*args,**kwargs):
    data=kwargs.get('data')
    if str(group.file.filename).startswith(str(scratch)+'/outputs/') and data is not None and np.asarray(data).ndim>0 and np.asarray(data).size>128 and 'compression' not in kwargs:
        kwargs['compression']='lzf'
    return original(group,name,*args,**kwargs)
h5py.Group.create_dataset=create_dataset
sys.path.insert(0,'/share/lws/projects/xdeeph/code')
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from evaluation.smoothness.noise_source import infer
import argparse
parser=argparse.ArgumentParser();parser.add_argument('command');parser.add_argument('--config',type=Path);parser.add_argument('--receipt',type=Path)
a=parser.parse_args();infer(a.config,a.receipt)
