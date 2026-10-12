from tasklib import *
s=module("retained_mechanism",R/"control/basis-seeds-followup-20261010-v1/mechanism.py")
from scipy import linalg
pc=s.pc;w=s.w;G=None
def initialize():
 global G
 G=s.sensitivity_module()
def sensitivity_one(ti):
 g=G;sid=g['inp']['train'][ti];si=g['ix'][sid];z=g['z'];label=w.npy(z,f'{si}:label.npy')
 for key,ref in [('edge_key',g['keys']),('x',g['atoms']),('shape_mask',g['shape']),('lattice',g['lat']),('overlap',g['ov'])]:assert np.array_equal(w.npy(z,f'{si}:{key}.npy'),ref)
 hb=pc.decode_graph_labels(label,g['shape'],g['keys'],g['counts'],g['common']);hk,_,_=pc.assemble_bloch(hb,g['keys'],g['counts'],g['lat'],g['points']);sensitivity=np.zeros(len(g['perm']),complex);maxev=0.;maxortho=0.
 for k,(h,s) in enumerate(zip(hk,g['sk'])):
  ev,c=linalg.eigh((h+h.conj().T)/2,s,subset_by_index=[0,287],driver='gvx',check_finite=False);maxev=max(maxev,float(abs(ev-g['ev'][ti,k]).max()));density=c[:,108:288]@c[:,108:288].conj().T
  if k==0:maxortho=float(abs(c.conj().T@s@c-np.eye(288)).max())
  for e,(rr,cc) in enumerate(g['slices']):sensitivity[g['boundaries'][e]:g['boundaries'][e+1]]+=g['phases'][k,e]*density[cc,rr].T.ravel()/16
 assert maxev<2e-8 and maxortho<1e-8
 np.save(E/'sensitivities'/f'{sid}.npy',sensitivity);return dict(structure_id=sid,max_eigenvalue_error=maxev,max_S_orthogonality=maxortho)
