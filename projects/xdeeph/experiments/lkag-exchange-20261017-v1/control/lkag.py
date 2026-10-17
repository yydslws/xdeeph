"""Nonorthogonal, collinear projected LKAG; native H energies are eV."""
import numpy as np
from scipy.linalg import eigh,block_diag
from numpy.polynomial.legendre import leggauss

def assemble(keys,counts,blocks,k):
 off=np.r_[0,np.cumsum(counts)];a=np.zeros((off[-1],off[-1]),complex)
 for key,b in zip(keys,blocks):
  i,j=key[3:];a[off[i]:off[i+1],off[j]:off[j+1]]+=b*np.exp(2j*np.pi*np.dot(k,key[:3]))
 err=np.max(abs(a-a.conj().T));assert err<1e-5,err
 return (a+a.conj().T)/2

def spin_project(blocks,counts,keys,axis):
 nx,ny,nz=axis;theta=np.arccos(np.clip(nz,-1,1));phi=np.arctan2(ny,nx)
 U=np.array([[np.cos(theta/2),-np.exp(-1j*phi)*np.sin(theta/2)],[np.exp(1j*phi)*np.sin(theta/2),np.cos(theta/2)]])
 up=[];dn=[];discard=0
 for b,key in zip(blocks,keys):
  ni,nj=counts[key[3]],counts[key[4]];a=b.reshape(2,ni,2,nj);r=np.einsum('as,aibj,bt->sitj',U.conj(),a,U).reshape(2*ni,2*nj)
  up.append(r[:ni,:nj]);dn.append(r[ni:,nj:]);discard=max(discard,float(abs(r[:ni,nj:]).max()))
 return up,dn,discard

def pairs(rec,counts):
 ids=np.flatnonzero(np.isin(rec['x'],[24,28]));pos=rec['pos'];lat=rec['lattice'].reshape(3,3);rows=[]
 for i in ids:
  for j in ids:
   for a in range(-2,3):
    for b in range(-2,3):
     R=np.array([a,b,0]);d=float(np.linalg.norm(pos[j]+R@lat-pos[i]))
     if d>1e-5:rows.append((d,int(i),int(j),R))
 rows.sort(key=lambda r:r[0]);shells=[]
 for d,*_ in rows:
  if not shells or d-shells[-1]>.15:shells.append(d)
  if len(shells)==4:break
 out=[]
 for d,i,j,R in rows:
  sh=int(np.argmin(abs(np.array(shells[:3])-d)))
  if abs(shells[sh]-d)<.15:out.append(dict(i=i,j=j,R=R.tolist(),distance=d,shell=sh+1))
 return out

class Spectrum:
 def __init__(self,keys,counts,S,up,dn,nelec,nk):
  self.k=np.array([[a/nk,b/nk,0] for a in range(nk) for b in range(nk)]);self.nk=nk;self.off=np.r_[0,np.cumsum(counts)];self.es=[];self.cs=[]
  for h in [up,dn]:
   es=[];cs=[]
   for k in self.k:
    e,c=eigh(assemble(keys,counts,h,k),assemble(keys,counts,S,k),check_finite=False);es.append(e);cs.append(c)
   self.es.append(np.array(es));self.cs.append(np.array(cs))
  all_e=np.sort(np.concatenate(self.es).ravel());nocc=nelec*len(self.k);self.ef=float((all_e[nocc-1]+all_e[nocc])/2);self.gap=float(all_e[nocc]-all_e[nocc-1]);self.bottom=float(all_e[0]-5)
 def integrate(self,delta,bonds,nz):
  t,w=leggauss(nz);theta=np.pi*(1-t)/2;center=(self.ef+self.bottom)/2;radius=(self.ef-self.bottom)/2
  z=center+radius*np.cos(theta)+10j*np.sin(theta);dz=(radius*np.sin(theta)-10j*np.cos(theta))*np.pi/2*w
  atoms=sorted(delta);ix=np.concatenate([np.arange(self.off[a],self.off[a+1]) for a in atoms]);idx={a:np.flatnonzero(np.isin(ix,np.arange(self.off[a],self.off[a+1]))) for a in atoms};projected=[c[:,ix,:] for c in self.cs];shapes=np.array([x['R'] for x in bonds]);unique=np.unique(shapes,axis=0);phase=np.exp(-2j*np.pi*unique@self.k.T)/len(self.k);rindex={tuple(r):i for i,r in enumerate(unique)};ans=np.zeros(len(bonds),complex)
  for zz,ww in zip(z,dz):
   greens=[]
   for es,cs in zip(self.es,projected):
    g=np.einsum('kan,kn,kbn->kab',cs,1/(zz-es),cs.conj(),optimize=True);greens.append(np.einsum('rk,kab->rab',phase,g,optimize=True))
   for p,b in enumerate(bonds):
    i,j,R=b['i'],b['j'],tuple(b['R']);a=greens[0][rindex[R]][np.ix_(idx[i],idx[j])];rev=tuple(-np.array(R));bb=greens[1][rindex[rev]][np.ix_(idx[j],idx[i])];ans[p]+=ww*np.trace(delta[i]@a@delta[j]@bb)
  return ans.imag/(4*np.pi)*1000,dict(ef_eV=self.ef,gap_eV=self.gap,bottom_eV=self.bottom,k=self.nk,contour=nz,z_real=z.real.tolist(),z_imag=z.imag.tolist(),dz_real=dz.real.tolist(),dz_imag=dz.imag.tolist())

def toy():
 from scipy.linalg import eigvalsh
 keys=np.array([[0,0,0,0,0],[0,0,0,1,1],[0,0,0,0,1],[0,0,0,1,0]]);counts=np.array([1,1]);S=[np.ones((1,1)),np.ones((1,1)),np.zeros((1,1)),np.zeros((1,1))];up=[np.array([[-1.]]),np.array([[-1.]]),np.array([[-.3]]),np.array([[-.3]])];dn=[np.array([[1.]]),np.array([[1.]]),np.array([[-.3]]),np.array([[-.3]])];b=[dict(i=0,j=1,R=[0,0,0])];spec=Spectrum(keys,counts,S,up,dn,1,1);J,_=spec.integrate({0:np.array([[-2.]]),1:np.array([[-2.]])},b,256);J=J[0]/1000
 def energy(t):
  h=np.array([[-np.cos(t),-np.sin(t),-.3,0],[-np.sin(t),np.cos(t),0,-.3],[-.3,0,-1,0],[0,-.3,0,1.]])
  return eigvalsh(h)[0]
 fd=[(energy(t)-energy(0))/t**2 for t in [.01,.005,.0025]]
 return dict(J_eV=J,finite_difference_eV=fd,passed=all(abs(f/J-1)<.01 for f in fd),convention='E=-sum_ordered J ei.ej; one rotated dimer moment dE/theta^2=J')
if __name__=='__main__':
 import json;print(json.dumps(toy(),indent=2))
