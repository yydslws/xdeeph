import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'/share/lws/projects/xdeeph/code')
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from evaluation.smoothness.noise_source import infer
import argparse
parser=argparse.ArgumentParser();parser.add_argument('command');parser.add_argument('--config',type=Path);parser.add_argument('--receipt',type=Path)
a=parser.parse_args();infer(a.config,a.receipt)
