import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import numpy as np
from scipy.linalg import block_diag,eigvalsh
from noncollinear import Response,SIGMA,project,assemble,tangent
from prepare import save,E
from lkag import toy
keys=np.array([[0,0,0,0,0],[0,0,0,1,1],[0,0,0,0,1],[0,0,0,1,0]]);counts=np.array([2,2]);I=np.eye(2);B=[np.diag([-1.,-.8]),np.diag([-.9,-1.1])];u=np.array([[.6,0,.8],[0,.8,.6]])
ly=np.array([[0,-1j],[1j,0]]);soc=.08*np.kron(SIGMA[2],ly);hop=-.25*np.eye(4)+.04j*np.kron(SIGMA[1],I);H=[np.kron(np.einsum('a,aij->ij',e,SIGMA),b)+soc+np.kron(np.eye(2),np.diag([-.2,.3])) for e,b in zip(u,B)]+[hop,hop.conj().T];S=[I,I,.08*I,.08*I];mag=np.c_[np.ones((2,2)),np.rad2deg(np.arccos(u[:,2])),np.rad2deg(np.arctan2(u[:,1],u[:,0]))];rec=dict(edge_key=keys,x=np.array([28,28]),magmom=mag);bonds=[dict(i=0,j=1,R=[0,0,0],shell=1),dict(i=1,j=0,R=[0,0,0],shell=1)];sp=Response(rec,counts,S,H,2,1,bonds);r=sp.integrate(256);assert max(np.linalg.norm(sp.B[i]-B[i]) for i in range(2))<1e-12
sm=assemble(keys,2*counts,[block_diag(s,s) for s in S],np.zeros(3));h0=assemble(keys,2*counts,H,np.zeros(3))
def energy(q):
 h=h0.copy()
 for i in range(2):
  n=np.linalg.norm(q[i]);v=u[i]*np.cos(n)+(sp.T[i]@q[i])*(np.sin(n)/n if n else 1);h[4*i:4*i+4,4*i:4*i+4]+=np.kron(np.einsum('a,aij->ij',v-u[i],SIGMA),B[i])
 return eigvalsh(h,sm)[:2].sum()*1000
checks=[]
for eps in [.01,.005,.0025]:
 fd=np.zeros((2,2));tor=np.zeros((2,2))
 for i in range(2):
  for a in range(2):
   q=np.zeros((2,2));q[i,a]=eps;tor[i,a]=(energy(q)-energy(-q))/(2*eps)
 for a in range(2):
  for b in range(2):
   v=0
   for si in [-1,1]:
    for sj in [-1,1]:
     q=np.zeros((2,2));q[0,a]=si*eps;q[1,b]=sj*eps;v+=si*sj*energy(q)
   fd[a,b]=v/(4*eps**2)
 err=float(np.linalg.norm(fd-np.array(r['bond_K_meV'])[0])/np.linalg.norm(fd));terr=float(np.linalg.norm(tor-sp.torque)/np.linalg.norm(tor));checks.append(dict(eps=eps,K_FD_meV=fd.tolist(),K_relative_error=err,torque_relative_error=terr));assert err<.01 and terr<.01
# Pure geometry: exact isotropic bilinear energy must project to its coefficient.
M=np.array([sp.T[0].T@sp.T[1]]);J,res=project(-2*.037*M,M);assert abs(J[0]-.037)<1e-12 and res[0]<1e-12
# Change tangent bases independently: isotropic projection and residual invariant.
a=.37;b=-.61;O=lambda t:np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);K=np.array(r['bond_K_meV'])[:1];j1,rr1=project(K,M);j2,rr2=project(np.array([O(a).T@K[0]@O(b)]),np.array([O(a).T@M[0]@O(b)]));assert np.max(abs(j1-j2))<1e-12 and np.max(abs(rr1-rr2))<1e-12
# Collinear limit agrees with the scalar LKAG dimer.
ct=np.ones(2,dtype=int);Hs=[np.diag([-1.,1.]),np.diag([-1.,1.]),-.3*np.eye(2),-.3*np.eye(2)];Ss=[np.ones((1,1)),np.ones((1,1)),np.zeros((1,1)),np.zeros((1,1))];cr=dict(edge_key=keys,x=np.array([28,28]),magmom=np.array([[1,1,0,0],[1,1,0,0.]]));col=Response(cr,ct,Ss,Hs,1,1,bonds).integrate(256);ref=toy()['J_eV']*1000;assert abs(col['J_meV'][0]/ref-1)<1e-8
out=dict(passed=True,cpu_only=True,precision='float64/complex128',job_id=os.environ.get('SLURM_JOB_ID'),noncollinear_SOC_nonorthogonal=dict(contour_K_meV=r['bond_K_meV'][0],torque_meV=r['torque_meV'],finite_difference=checks),SOC_not_in_rotated_field=True,tangent_basis_invariant=True,isotropic_Heisenberg_recovery=True,collinear_J_meV=col['J_meV'][0],scalar_LKAG_J_meV=ref)
save(E/'noncollinear-method-checks.json',out);print(out)
