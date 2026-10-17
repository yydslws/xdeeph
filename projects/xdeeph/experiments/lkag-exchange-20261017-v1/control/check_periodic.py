"""Check separately labelled periodic images against a finite-ring Hessian."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import numpy as np
from scipy.linalg import eigvalsh
from noncollinear import Response,SIGMA
from prepare import E,save
keys=[[0,0,0,0,0]];H=[np.diag([-1.,1.])];S=[np.ones((1,1))]
for r,t in [(1,-.3),(3,-.08)]:
 for sign in [-1,1]:keys.append([sign*r,0,0,0,0]);H.append(t*np.eye(2));S.append(np.zeros((1,1)))
rec=dict(edge_key=np.array(keys),x=np.array([28]),magmom=np.array([[1,1,0,0.]]));bonds=[dict(i=0,j=0,R=[r,0,0],shell=r) for r in [1,2,3]];sp=Response(rec,np.array([1]),S,H,1,12,bonds);res=sp.integrate(256)
N=12;h=np.kron(np.eye(N),np.diag([-1.,1.])).astype(np.complex128)
for i in range(N):
 for shift,t in [(1,-.3),(-1,-.3),(3,-.08),(-3,-.08)]:j=(i+shift)%N;h[2*i:2*i+2,2*j:2*j+2]+=t*np.eye(2)
def energy(i,j,a,b):
 x=h.copy()
 for site,angle in [(i,a),(j,b)]:x[2*site:2*site+2,2*site:2*site+2]+=-np.sin(angle)*SIGMA[0]-(np.cos(angle)-1)*SIGMA[2]
 return eigvalsh(x)[:N].sum()*1000
checks=[];eps=.0025
for index,r in enumerate([1,2,3]):
 mixed=sum(si*sj*energy(0,r,si*eps,sj*eps) for si in [-1,1] for sj in [-1,1])/(4*eps**2);fd=-mixed/2;j=res['bond_J_meV'][index];err=abs(fd-j)/max(abs(j),.01);assert err<.01;checks.append(dict(R=r,J_Green_meV=j,J_ring_FD_meV=fd,relative_difference=err))
assert abs(checks[0]['J_Green_meV']-checks[2]['J_Green_meV'])>.1
save(E/'periodic-image-check.json',dict(passed=True,job_id=os.environ.get('SLURM_JOB_ID'),description='1D primitive Bloch vs 12-site ring, distinct R=1,2,3',checks=checks));print(checks)
