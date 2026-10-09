import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv,hashlib,importlib.util
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/dft-label-audit-20261009-v1';OUT=ROOT/'results/NiBr2/dft-label-audit-20261009-v1'
UNIT='原始单位（推断为 eV）';PYTHON='/share/lws/environments/deeph/bin/python';RUNTIME='/share/lws/environments/deeph-xlafix/bin/python'
sys.path.insert(0,str(ROOT/'code'))
from evaluation import physical_consistency as pc
from evaluation.directional_benchmark_inputs import read_npy,npy_bytes,to_cartesian
from common.paths import file_sha256,checkpoint_binding
spec=importlib.util.spec_from_file_location('existing_energy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py');energy=importlib.util.module_from_spec(spec);spec.loader.exec_module(energy)
def load(p):return json.loads(Path(p).read_text())
def plan():return load(C/'plan.json')
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write(p,rows,fields=None):
    with Path(p).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def readcsv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def table(headers,rows):
    def fmt(x):return f'{x:.7g}' if isinstance(x,float) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows]
