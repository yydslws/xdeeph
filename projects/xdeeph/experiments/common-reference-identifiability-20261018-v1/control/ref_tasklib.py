import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,hashlib,importlib.util,zipfile,io
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
NI=R/'experiments/ni3d-onsite-shift-20261012-v1';V=R/'experiments/j-error-decomposition-20261012-v2';M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism';OSC=R/'experiments/onsite-shift-correction-20261017-v1'
sys.path[:0]=[str(OSC/'control/deps'),str(R/'code'),str(R/'control/storage-slim-20261011/v2'),str(R/'control/robust-implied-exchange-20261010-v1')]
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
class Protect:
 def __init__(self,name):self.path=C/name;self.h={}
 def add(self,p):
  p=Path(p);key=str(p)
  if key not in self.h:
   self.h[key]=sha(p);save(self.path.with_suffix('.before.json'),self.h)
  return p
 def js(self,p):return json.loads(self.add(p).read_text())
 def arr(self,p):
  with np.load(self.add(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def finish(self):
  after={p:sha(p) for p in self.h};save(self.path.with_suffix('.after.json'),dict(all_unchanged=after==self.h,files=after));assert after==self.h

def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
from regression import regress,DELTA

def jfit(x,y):return -regress(x,y,huber=True)[0][...,0,:]/27

def common_fit(x,total,bins):
 if x.ndim==2:x=x[None];total=total[None];bins=bins[None]
 b,a,info=regress(x,total[...,None],huber=True)
 res=total-np.einsum('bni,bi->bn',x,b[:,:,0])-a[:,0,None]
 w=np.minimum(1,DELTA*np.array(info['scale'])[:,0,None]/np.maximum(abs(res),1e-30))
 d=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=-1)
 return -np.linalg.solve(np.einsum('bni,bn,bnj->bij',d,w,d),np.einsum('bni,bn,bnt->bit',d,w,bins))[:,1]/27
