import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import sys,json,csv,hashlib,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph')
C=ROOT/'control/robust-implied-exchange-20261010-v1'
OUT=ROOT/'results/NiBr2/robust-implied-exchange-20261010-v1'
PRIOR=ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1'
UNIT='原始单位（推断为 eV）'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import read_npy,npy_bytes,to_cartesian
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def save(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def write(p,rr):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def entry(label):return next(m for m in read(C/'plan.json')['models'] if m['label']==label)

