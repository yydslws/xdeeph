"""Frozen onsite exchange-field transverse magnetic-force response.
Full noncollinear/SOC H, nonorthogonal S, atom-major spinor blocks.
This computes a tangent Hessian, not an underdetermined full exchange tensor.
"""
import time
import numpy as np
from scipy.linalg import eigh,block_diag
from numpy.polynomial.legendre import leggauss
from lkag import assemble,pairs
SIGMA=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)

def directions(mag):
 mag=np.asarray(mag,np.float64);th,ph=np.deg2rad(mag[:,2]),np.deg2rad(mag[:,3]);return np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]
def tangent(e):
 axis=np.eye(3)[np.argmin(abs(e))];t=np.cross(axis,e);t/=np.linalg.norm(t);return np.stack([t,np.cross(e,t)],axis=1)
def spinparts(h):
 n=len(h)//2;return np.array([(h[:n,n:]+h[n:,:n])/2,(h[n:,:n]-h[:n,n:])/(2j),(h[:n,:n]-h[n:,n:])/2])
def fields(keys,counts,H,u):
 B={};T={};V={};audit=[]
 for key,h in zip(keys,H):
  if np.any(key[:3]) or key[3]!=key[4]:continue
  i=int(key[3])
  if np.linalg.norm(u[i])<.5:continue
  hv=spinparts(h);odd=hv.real;bi=np.einsum('a,aij->ij',u[i],odd);bi=(bi+bi.T)/2;ti=tangent(u[i]);vi=np.array([np.kron(ti[:,a]@SIGMA.transpose(1,0,2) if False else np.einsum('a,aij->ij',ti[:,a],SIGMA),bi) for a in range(2)])
  B[i]=bi;T[i]=ti;V[i]=vi
  den=max(float(np.linalg.norm(odd)),1e-30);audit.append(dict(atom=i,B_norm_eV=float(np.linalg.norm(bi)),transverse_field_fraction=float(np.linalg.norm(odd-u[i,:,None,None]*bi)/den),T_even_SOC_vector_norm_eV=float(np.linalg.norm(hv.imag))))
 return B,T,V,audit

def project(K,M):
 j=-np.einsum('bij,bij->b',K,M)/(2*np.einsum('bij,bij->b',M,M));res=K+2*j[:,None,None]*M;rn=np.linalg.norm(res,axis=(1,2))/np.maximum(np.linalg.norm(K,axis=(1,2)),1e-30);return j,rn

class Response:
 def __init__(self,rec,counts,S,H,nelec,nk,bonds=None):
  start=time.time();self.k=np.array([[a/nk,b/nk,0] for a in range(nk) for b in range(nk)],np.float64);self.nk=nk;self.counts=counts;self.off=np.r_[0,np.cumsum(2*counts)];u=directions(rec['magmom']);u[~np.isin(rec['x'],[24,28])]=0
  self.u=u;self.B,self.T,self.V,self.field_audit=fields(rec['edge_key'],counts,H,u);self.atoms=sorted(self.B);self.bonds=bonds if bonds is not None else pairs(rec,counts)
  self.M=np.array([self.T[b['i']].T@self.T[b['j']] for b in self.bonds]);self.vertices_i=np.array([self.V[b['i']] for b in self.bonds]);self.vertices_j=np.array([self.V[b['j']] for b in self.bonds]);self.norb=2*int(counts[self.atoms[0]]);assert all(2*counts[a]==self.norb for a in self.atoms)
  ix=np.concatenate([np.arange(self.off[a],self.off[a+1]) for a in self.atoms]);atomoff={a:i*self.norb for i,a in enumerate(self.atoms)};self.ii=np.array([np.arange(atomoff[b['i']],atomoff[b['i']]+self.norb) for b in self.bonds]);self.jj=np.array([np.arange(atomoff[b['j']],atomoff[b['j']]+self.norb) for b in self.bonds]);self.total=len(ix)
  translations=np.unique(np.array([b['R'] for b in self.bonds]+[(-np.array(b['R'])).tolist() for b in self.bonds]),axis=0);lookup={tuple(r):i for i,r in enumerate(translations)};self.ridx=np.array([lookup[tuple(b['R'])] for b in self.bonds]);self.rev=np.array([lookup[tuple(-np.array(b['R']))] for b in self.bonds]);self.phase=np.exp(-2j*np.pi*translations@self.k.T)/len(self.k)
  spatialS=[block_diag(s,s) for s in S];es=[];cs=[];torque=np.zeros((len(self.atoms),2));minS=1e99;herm=0
  for k in self.k:
   h=assemble(rec['edge_key'],2*counts,H,k);s=assemble(rec['edge_key'],2*counts,spatialS,k);ev,c=eigh(h,s,check_finite=False,driver='gvd');es.append(ev);cp=c[ix];cs.append(cp)
   for j,a in enumerate(self.atoms):
    occ=cp[j*self.norb:(j+1)*self.norb,:nelec];rho=occ@occ.conj().T;torque[j]+=np.einsum('aij,ji->a',self.V[a],rho).real/len(self.k)
  self.es=np.array(es);self.cs=np.array(cs);self.csh=self.cs.conj().transpose(0,2,1);self.gap=float(self.es[:,nelec].min()-self.es[:,nelec-1].max());self.ef=float((self.es[:,nelec].min()+self.es[:,nelec-1].max())/2);self.bottom=float(self.es.min()-5);self.torque=torque*1000;self.diagonalize_seconds=time.time()-start
  if self.gap<=0:raise ValueError(f'No global insulating gap: {self.gap} eV; metallic reference requires separate integration protocol')
 def integrate(self,nz):
  start=time.time();t,w=leggauss(nz);theta=np.pi*(1-t)/2;r=(self.ef-self.bottom)/2;c=(self.ef+self.bottom)/2;zs=c+r*np.cos(theta)+10j*np.sin(theta);dzs=(r*np.sin(theta)-10j*np.cos(theta))*np.pi/2*w;ans=np.zeros((len(self.bonds),2,2),complex)
  for z,dz in zip(zs,dzs):
   g=np.matmul(self.cs/(z-self.es)[:,None,:],self.csh);gr=(self.phase@g.reshape(len(self.k),-1)).reshape(len(self.phase),self.total,self.total)
   gij=gr[self.ridx[:,None,None],self.ii[:,:,None],self.jj[:,None,:]];gji=gr[self.rev[:,None,None],self.jj[:,:,None],self.ii[:,None,:]]
   a=self.vertices_i@gij[:,None];b=self.vertices_j@gji[:,None];ans+=dz*np.einsum('baij,bcji->bac',a,b,optimize=True)
  K=-ans.imag/np.pi*1000;J,res=project(K,self.M);shells=np.array([b.get('shell',1) for b in self.bonds]);means=np.array([J[shells==s].mean() for s in sorted(set(shells))]);torque=self.torque
  return dict(J_meV=means.tolist(),J13_meV=float(means[0]+means[2]) if len(means)==3 else None,bond_J_meV=J.tolist(),bond_K_meV=K.tolist(),bond_M=self.M.tolist(),bond_residual_fraction=res.tolist(),residual_mean=float(res.mean()),torque_atoms=self.atoms,torque_meV=torque.tolist(),torque_rms_meV=float(np.sqrt(np.mean(torque**2))),torque_max_meV=float(abs(torque).max()),gap_eV=self.gap,ef_eV=self.ef,bottom_eV=self.bottom,k=self.nk,contour=nz,diagonalize_seconds=self.diagonalize_seconds,integrate_seconds=time.time()-start,field_audit=self.field_audit,bonds=self.bonds,quadrature=dict(real=zs.real.tolist(),imag=zs.imag.tolist(),dz_real=dzs.real.tolist(),dz_imag=dzs.imag.tolist()))

def close(a,b):
 x,y=np.array(a['J_meV']),np.array(b['J_meV']);jr=float(np.max(abs(x-y)/np.maximum(abs(y),.01)));ka,kb=np.array(a['bond_K_meV']),np.array(b['bond_K_meV']);shell=np.array([r.get('shell',1) for r in b['bonds']]);kr=max(float(np.linalg.norm((ka-kb)[shell==s])/max(np.linalg.norm(kb[shell==s]),.01)) for s in set(shell));return dict(passed=jr<.01 and kr<.01,J_relative_change=jr,K_relative_change=kr)
