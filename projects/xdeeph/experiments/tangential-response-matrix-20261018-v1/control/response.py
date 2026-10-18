"""Central differences of occupied-band Hellmann--Feynman gradients."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from scipy.linalg import eigh,block_diag
from concurrent.futures import ProcessPoolExecutor
from noncollinear import directions,fields,SIGMA
from lkag import assemble
from threadpoolctl import threadpool_limits
STATE=None

def rotation(u,T,q):
 r=np.linalg.norm(q)
 if r<1e-15:return u.copy(),T.copy()
 si=np.sin(r)/r;co=np.cos(r)
 e=u*co+(T@q)*si
 jac=T*si-u[:,None]*(si*q)[None,:]+(T@q)[:,None]*(((r*np.cos(r)-np.sin(r))/r**3)*q)[None,:]
 return e,jac

def at_k(k):
 rec,counts,S,H,nelec,nk,hs,validate=STATE
 threadpool_limits(limits=1)
 u=directions(rec['magmom']);u[~np.isin(rec['x'],[24,28])]=0
 B,T,V,_=fields(rec['edge_key'],counts,H,u);atoms=sorted(B);d=2*len(atoms);off=np.r_[0,np.cumsum(2*counts)]
 hk=assemble(rec['edge_key'],2*counts,H,k);sk=assemble(rec['edge_key'],2*counts,[block_diag(s,s) for s in S],k)
 sl={a:slice(off[a],off[a+1]) for a in atoms}
 def evaluate(q):
  h=hk.copy();vertices={}
  for j,a in enumerate(atoms):
   e,jac=rotation(u[a],T[a],q[2*j:2*j+2]);h[sl[a],sl[a]]+=np.kron(np.einsum('a,aij->ij',e-u[a],SIGMA),B[a]);vertices[a]=[np.kron(np.einsum('a,aij->ij',jac[:,b],SIGMA),B[a]) for b in range(2)]
  ev,c=eigh(h,sk,check_finite=False,driver='gvd');occ=c[:,:nelec];g=[]
  for a in atoms:
   z=occ[sl[a]];rho=z@z.conj().T;g.extend([np.einsum('ij,ji',v,rho).real for v in vertices[a]])
  return ev[:nelec].sum(),np.array(g),ev[nelec-1],ev[nelec]
 q=np.zeros(d);e0,g0,ho,lu=evaluate(q);levels=[]
 for h in hs:
  K=np.zeros((d,d));tg=np.zeros(d);emin=[];emax=[]
  for j in range(d):
   q[j]=h;ep,gp,hp,lp=evaluate(q);q[j]=-h;em,gm,hm,lm=evaluate(q);q[j]=0
   K[:,j]=(gp-gm)/(2*h);tg[j]=(ep-em)/(2*h);emin.extend([lp,lm]);emax.extend([hp,hm])
   if j==0:diag=(ep-2*e0+em)/h**2
  mix=None
  if validate:
   ee=[]
   for a,b in [(1,1),(1,-1),(-1,1),(-1,-1)]:
    q[0]=a*h;q[3]=b*h;ee.append(evaluate(q)[0])
   q[:]=0;mix=(ee[0]-ee[1]-ee[2]+ee[3])/(4*h*h)
  levels.append(dict(K=K,gradient_fd=tg,diag=diag,mix=mix,ho=max(emax),lu=min(emin)))
 return dict(energy=e0,gradient=g0,ho=ho,lu=lu,levels=levels,atoms=atoms)

def solve(rec,counts,S,H,nelec,nk,workers=8,validate=False):
 global STATE
 hs=[.02,.01,.005];STATE=(rec,counts,S,H,nelec,nk,hs,validate)
 ks=[np.array([a/nk,b/nk,0]) for a in range(nk) for b in range(nk)]
 with ProcessPoolExecutor(max_workers=workers) as pool:r=list(pool.map(at_k,ks))
 g=np.mean([x['gradient'] for x in r],axis=0)*1000;levels=[];passed=True
 for j,h in enumerate(hs):
  K=np.mean([x['levels'][j]['K'] for x in r],axis=0)*1000;fd=np.mean([x['levels'][j]['gradient_fd'] for x in r],axis=0)*1000
  rel=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-4))
  sym=rel(K,K.T);tc=rel(fd,g);diag=float(np.mean([x['levels'][j]['diag'] for x in r])*1000);dc=abs(diag-K[0,0])/max(abs(K[0,0]),1e-4)
  mix=float(np.mean([x['levels'][j]['mix'] for x in r])*1000) if validate else None;mc=abs(mix-K[0,3])/max(abs(K[0,3]),1e-4) if validate else 0
  gap=min(x['levels'][j]['lu'] for x in r)-max(x['levels'][j]['ho'] for x in r)
  v=dict(h=h,K_meV=K.tolist(),torque_meV=(-fd).reshape(-1,2).tolist(),symmetry_residual=sym,torque_energy_check=tc,diagonal_energy_check=dc,mixed_energy_check=mc,mixed_energy_value=mix,diagonal_energy_value=diag,gap_eV=gap)
  if j:
   prev=levels[-1];v['K_change']=rel(np.array(prev['K_meV']),K);v['T_change']=rel(np.array(prev['torque_meV']),-fd.reshape(-1,2))
  levels.append(v)
  passed=passed and sym<1e-3 and tc<.01 and dc<.01 and mc<.01 and gap>0
 passed=passed and all(v['K_change']<.01 and v['T_change']<.01 for v in levels[1:])
 K=np.array(levels[-1]['K_meV']);atoms=r[0]['atoms'];u=directions(rec['magmom']);_,T,_,audit=fields(rec['edge_key'],counts,H,np.where(np.isin(rec['x'],[24,28])[:,None],u,0))
 blocks=[]
 for i,a in enumerate(atoms):
  for j,b in enumerate(atoms):
   block=K[2*i:2*i+2,2*j:2*j+2];ev=np.linalg.eigvals(block);blocks.append(dict(i=a,j=b,K_meV=block.tolist(),eigenvalues_real=ev.real.tolist(),eigenvalues_imag=ev.imag.tolist(),singular_values=np.linalg.svd(block,compute_uv=False).tolist()))
 return dict(passed=bool(passed),k=nk,steps=levels,selected_h=hs[-1],K_meV=K.tolist(),torque_meV=levels[-1]['torque_meV'],torque_HF_meV=(-g).reshape(-1,2).tolist(),atoms=atoms,tangent_basis={str(a):T[a].tolist() for a in atoms},eigenvalues_meV=np.linalg.eigvalsh((K+K.T)/2).tolist(),blocks=blocks,field_audit=audit,energy_eV=float(np.mean([x['energy'] for x in r])),gap_eV=min(x['lu'] for x in r)-max(x['ho'] for x in r))
