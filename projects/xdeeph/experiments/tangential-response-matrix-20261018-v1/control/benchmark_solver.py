import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,zipfile,time,json
from pathlib import Path
import run as w
import numpy as np
from scipy.linalg import eigh,block_diag
from lkag import assemble
from noncollinear import fields,directions
from threadpoolctl import threadpool_limits
mi=int(sys.argv[1]);m=w.MS[mi];root=w.E/'pilot'/m['id']/w.SEL[m['material']]['selected'][0]['id'];receipt=json.loads((root/'run/receipt.json').read_text());scratch=Path(receipt['scratch']);graph=next((scratch/'graphs').glob('*.npz'))
with zipfile.ZipFile(graph) as z:rec=w.p.record(z,0)
prot=w.p.Protection(w.C/('solver-benchmark-protection-'+m['material']));counts,S=w.p.sb_for(rec,m['material'],prot);H=w.p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);hk=assemble(rec['edge_key'],2*counts,H,np.zeros(3));sk=assemble(rec['edge_key'],2*counts,[block_diag(s,s) for s in S],np.zeros(3));nelec=288 if m['material']=='NiBr2' else 280
u=directions(rec['magmom']);u[~np.isin(rec['x'],[24,28])]=0;_,_,V,_=fields(rec['edge_key'],counts,H,u);off=np.r_[0,np.cumsum(2*counts)]
def gradient(c):
 out=[]
 for a in sorted(V):
  occ=c[off[a]:off[a+1],:nelec];rho=occ@occ.conj().T;out.extend(np.einsum('aij,ji->a',V[a],rho).real)
 return np.array(out)
with threadpool_limits(limits=1):
 t=time.time();e,c=eigh(hk,sk,check_finite=False,driver='gvd');slow=time.time()-t;g=gradient(c)
 t=time.time();f,d=eigh(hk,sk,check_finite=False,driver='gvx',subset_by_index=[0,nelec]);fast=time.time()-t;gg=gradient(d)
v=dict(material=m['material'],dimension=len(hk),gvd_seconds=slow,gvx_seconds=fast,speedup=slow/fast,max_occupied_eigenvalue_error_eV=float(abs(e[:nelec+1]-f).max()),occupied_energy_error_eV=float(abs(e[:nelec].sum()-f[:nelec].sum())),gradient_error_meV=float(np.linalg.norm(g-gg)*1000));v['passed']=v['max_occupied_eigenvalue_error_eV']<1e-10 and v['gradient_error_meV']<1e-7;w.save(w.C/('solver-benchmark-'+m['material']+'.json'),v);print(json.dumps(v),flush=True);prot.finish()
