"""CPU/fp64 method checks; deliberately does not bypass material-reference gate."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from lkag import Spectrum,toy
from prepare import save
E=Path(__file__).resolve().parents[1]
start=time.time();t=toy();assert t['passed']
# Independent nonorthogonal dimer: S couples sites, spin independent. Rotate only
# the onsite exchange field; compare contour integral with an exact occupied-pole
# residue and with the mixed band-energy derivative at fixed particle number.
keys=np.array([[0,0,0,0,0],[0,0,0,1,1],[0,0,0,0,1],[0,0,0,1,0]]);counts=np.array([1,1]);S=[np.array([[v]]) for v in [1,1,.12,.12]];up=[np.array([[v]]) for v in [-1,-1,-.3,-.3]];dn=[np.array([[v]]) for v in [1,1,-.3,-.3]];bonds=[dict(i=0,j=1,R=[0,0,0])];sp=Spectrum(keys,counts,S,up,dn,1,1)
e0=sp.es[0][0];e1=sp.es[1][0];c0=sp.cs[0][0];c1=sp.cs[1][0];res=0.
for a in range(2):
 for b in range(2):
  f0=float(e0[a]<sp.ef);f1=float(e1[b]<sp.ef)
  res+=4*(c0[0,a]*c0[1,a].conj()*c1[1,b]*c1[0,b].conj()).real*(f0-f1)/(e0[a]-e1[b])
exact=-res/4*1000
values=[]
for nz in [32,64,128,256,512]:
 J,meta=sp.integrate({0:np.array([[-2.]]),1:np.array([[-2.]])},bonds,nz);values.append(dict(points=nz,J_meV=float(J[0]),relative_to_exact=float(abs(J[0]/exact-1))))
sm=np.kron(np.array([[1,.12],[.12,1]]),np.eye(2))
def energy(a,b):
 h=np.array([[-np.cos(a),-np.sin(a),-.3,0],[-np.sin(a),np.cos(a),0,-.3],[-.3,0,-np.cos(b),-np.sin(b)],[0,-.3,-np.sin(b),np.cos(b)]])
 return eigvalsh(h,sm)[0]
fd=[]
for theta in [.01,.005,.0025]:
 mixed=(energy(theta,theta)-energy(theta,-theta)-energy(-theta,theta)+energy(-theta,-theta))/(4*theta**2)
 fd.append(dict(theta=theta,J_meV=float(-mixed/2*1000),relative_to_exact=float(abs(-mixed/2*1000/exact-1))))
assert values[-1]['relative_to_exact']<1e-8
assert max(x['relative_to_exact'] for x in fd)<.01
out=dict(status='passed',cpu_only=True,precision='float64/complex128',job_id=os.environ.get('SLURM_JOB_ID'),orthogonal_dimer=t,nonorthogonal=dict(exact_residue_J_meV=exact,contour_convergence=values,mixed_finite_difference=fd),material_pilot_executed=False,elapsed_seconds=time.time()-start)
save(E/'method-checks.json',out)
# Persist quadrature itself for the independently checked small system.
_,meta=sp.integrate({0:np.array([[-2.]]),1:np.array([[-2.]])},bonds,512);save(E/'control/toy-contour.json',meta)
print(json.dumps(out,indent=2))
