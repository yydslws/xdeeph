import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,csv,hashlib,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/reference-bootstrap-multicurve-20261009-v1';OUT=ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1';OLD=ROOT/'results/NiBr2/heisenberg-reference-20261009-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import to_cartesian,read_npy,npy_bytes,tangent_basis,rotate_in_plane,from_cartesian
UNIT='原始单位（推断为 eV）';REFS=['cos_shell_only','cos_full','extended_1000']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def save(p,value):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def write(p,rr):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def feature_factory():
    bonds=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/Ni-neighbor-shell-bonds.csv')
    pairs=[(np.array([int(b['Ni_row']) for b in bonds if b['shell']==str(s)]),np.array([int(b['Ni_col']) for b in bonds if b['shell']==str(s)])) for s in [1,2,3]]
    def features(v):
        mag=np.linalg.norm(v,axis=2);u=v/mag[:,:,None]
        dots=[np.einsum('nbi,nbi->nb',v[:,a],v[:,b]) for a,b in pairs]
        cos=[np.einsum('nbi,nbi->nb',u[:,a],u[:,b]).mean(1) for a,b in pairs]
        assert np.allclose(dots[0].sum(1),dots[2].sum(1),rtol=0,atol=5e-13)
        nuisance=np.column_stack([mag,np.linalg.norm(v.sum(1),axis=1)])
        return dict(cos_shell_only=np.column_stack(cos[:2]),cos_full=np.column_stack([cos[0],cos[1],nuisance]),extended_1000=np.column_stack([dots[0].sum(1)/2,dots[1].sum(1)/2,nuisance,(dots[0]**2).sum(1)/2]))
    return features
def amplitudes(e):
    e=np.asarray(e);c=np.fft.fft(e[:72]-e[:72].mean())/72
    return float(2*abs(c[1])),float(2*abs(c[2]))
