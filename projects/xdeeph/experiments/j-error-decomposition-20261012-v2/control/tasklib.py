import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,hashlib,importlib.util,zipfile,io
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/j-error-decomposition-20261012-v2'; M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
OLD=R/'experiments/j-error-decomposition-20261011-v1'
WINDOWS=[(99,288),(104,288),(109,288),(114,288),(119,288),(109,278),(109,283)]
os.environ['MPLCONFIGDIR']=str(E/'control/mpl')
sys.path[:0]=[str(R/'code'),str(R/'control/basis-seeds-followup-20261010-v1'),str(R/'control/robust-implied-exchange-20261010-v1'),str(R/'control/storage-slim-20261011/v2')]
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 with Path(p).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def track(paths):
 p=E/'preservation-check.json';v=load(p) if p.exists() else {'files':{},'all_unchanged':None}
 for q in paths:
  q=Path(q)
  if q.is_file() and str(q) not in v['files']:v['files'][str(q)]={'start_sha256':sha(q)}
 save(p,v)
def finish_hashes():
 p=E/'preservation-check.json';v=load(p)
 for q,d in v['files'].items():d['end_sha256']=sha(q);d['unchanged']=d['end_sha256']==d['start_sha256']
 v['all_unchanged']=all(d['unchanged'] for d in v['files'].values());save(p,v)
def npy(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
from regression import regress

def jfit(x,y,huber=True):return -regress(x,y,huber=huber)[0][...,0,:]/27
