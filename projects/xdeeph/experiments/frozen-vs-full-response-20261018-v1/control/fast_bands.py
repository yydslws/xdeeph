"""Same eigensolves and density contraction as response_core.Bands.
Form whole occupied projectors with BLAS before slicing edge blocks; avoids
thousands of tiny threaded GEMMs. Validate against the original on first use.
"""
from response_core import *
class Bands(Bands):
 def evaluate(self,H,density=False):
  if not density:return super().evaluate(H,False)
  evs=[];cs=[]
  for k,L in zip(self.k,self.L):
   h=assemble(self.keys,2*self.counts,H,k);a=solve_triangular(L,h,lower=True,check_finite=False);a=solve_triangular(L,a.conj().T,lower=True,check_finite=False).conj().T;ev,c=eigh(a,check_finite=False,driver='evd');cs.append(solve_triangular(L.conj().T,c,lower=False,check_finite=False));evs.append(ev)
  evs=np.array(evs);order=np.argsort(evs.ravel());nocc=self.nelec*len(self.k);energy=float(evs.ravel()[order[:nocc]].sum()/len(self.k));gap=float(evs[:,self.nelec].min()-evs[:,self.nelec-1].max());occ=np.zeros(evs.size,bool);occ[order[:nocc]]=True;occ=occ.reshape(evs.shape)
  densities=np.array([c[:,mask].conj()@c[:,mask].T for c,mask in zip(cs,occ)]);rho=[]
  for key in self.keys:
   i,j=key[3:];a,b=slice(self.off[i],self.off[i+1]),slice(self.off[j],self.off[j+1]);phase=np.exp(2j*np.pi*(self.k@key[:3]))/len(self.k);rho.append(np.einsum('k,kij->ij',phase,densities[:,a,b],optimize=True))
  if not getattr(self,'density_equivalence_checked',False):
   original=super().evaluate(H,True);err=max(float(abs(a-b).max()) for a,b in zip(rho,original[2]));assert abs(energy-original[0])<=1e-10 and err<=1e-10,('density optimization changed numerics',energy-original[0],err);self.density_equivalence_checked=True;print('DENSITY_EQUIVALENCE',energy-original[0],err,flush=True)
  return energy,gap,rho
