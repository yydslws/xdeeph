from response_core import *
assert os.environ.get('SLURM_JOB_ID')
with threadpool_limits(limits=1):
 keys=np.array([[0,0,0,0,0],[0,0,0,1,1],[0,0,0,0,1],[0,0,0,1,0]]);counts=np.array([1,1]);S=[np.ones((1,1)),np.ones((1,1)),np.array([[.03]]),np.array([[.03]])];H=[np.diag([-1.,1.]).astype(complex),np.diag([-1.,1.]).astype(complex),-.3*np.eye(2,dtype=complex),-.3*np.eye(2,dtype=complex)];rec=dict(edge_key=keys,x=np.array([28,28]),magmom=np.array([[0.,1.,0.,0.],[0.,1.,0.,0.]]));band=Bands(rec,counts,S,1,1);e,_,W=band.evaluate(H,True);u=unit(rec);v=u.copy();a=.2;v[0]=[np.sin(a),0,np.cos(a)];F=freeze(H,keys,counts,u,v);f,_,_=band.evaluate(F);rot=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]);G=freeze(H,keys,counts,u,u@rot.T);g,_,_=band.evaluate(G)
 rng=np.random.default_rng(20261018);delta=[]
 for n,h in enumerate(H):
  if n<2:
   d=rng.normal(size=h.shape)+1j*rng.normal(size=h.shape);delta.append((d+d.conj().T)*.01)
  elif n==2:delta.append((rng.normal(size=h.shape)+1j*rng.normal(size=h.shape))*.01)
  else:delta.append(delta[2].conj().T)
 h=1e-4;ep,_,_=band.evaluate([a+h*b for a,b in zip(H,delta)]);em,_,_=band.evaluate([a-h*b for a,b in zip(H,delta)]);fd=(ep-em)/(2*h);lin=sum(np.sum(w*d).real for w,d in zip(W,delta));parts=decomposition(delta,W,rec,S);checks=dict(global_noSOC_energy_error_eV=abs(g-e),local_rotation_energy_change_eV=f-e,density_derivative=lin,central_difference=fd,density_relative_error=abs(fd-lin)/max(abs(lin),1e-12),decomposition_closure=abs(sum(parts.values())-lin),zero_field_identity=max(float(abs(a-b).max()) for a,b in zip(H,freeze(H,keys,counts,u,u))))
 assert checks['global_noSOC_energy_error_eV']<1e-12 and checks['density_relative_error']<1e-6 and checks['decomposition_closure']<1e-12 and checks['zero_field_identity']==0
 save(E/'method-checks.json',dict(passed=True,checks=checks));print(checks)
