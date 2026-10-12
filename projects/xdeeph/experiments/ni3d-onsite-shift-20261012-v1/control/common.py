import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,hashlib,importlib.util,zipfile,io
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/ni3d-onsite-shift-20261012-v1';V=R/'experiments/j-error-decomposition-20261012-v2';M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
os.environ['MPLCONFIGDIR']=str(E/'control/mpl')
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2'),str(R/'control/robust-implied-exchange-20261010-v1')]
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def npy(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
from regression import regress,DELTA
def jfit(x,y):return -regress(x,y,huber=True)[0][...,0,:]/27
# Exactly v2's common-total Huber weights for every decomposition column.
def contribution(x,total,bins):
 b,a,info=regress(x,total[...,None],huber=True)
 if x.ndim==2:
  res=total-x@b[0,:,0]-a[0,0];w=np.minimum(1,DELTA*info['scale'][0][0]/np.maximum(abs(res),1e-30));d=np.column_stack([np.ones(len(x)),x]);co=np.linalg.lstsq(d*np.sqrt(w)[:,None],bins*np.sqrt(w)[:,None],rcond=None)[0];return -b[0,0,0]/27,-co[1]/27
 res=total-np.einsum('bni,bi->bn',x,b[:,:,0])-a[:,0,None];w=np.minimum(1,DELTA*np.array(info['scale'])[:,0,None]/np.maximum(abs(res),1e-30));d=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=-1);lhs=np.einsum('bni,bn,bnj->bij',d,w,d);rhs=np.einsum('bni,bn,bnt->bit',d,w,bins);return -b[:,0,0]/27,-np.linalg.solve(lhs,rhs)[:,1]/27

def finish_hashes():
 v=load(E/'preservation-check.json')
 for p,d in v['files'].items():d.update(end_sha256=sha(p));d['unchanged']=d['end_sha256']==d['start_sha256']
 v['all_unchanged']=all(d['unchanged'] for d in v['files'].values());v['phase']='end';save(E/'preservation-check.json',v);assert v['all_unchanged']
