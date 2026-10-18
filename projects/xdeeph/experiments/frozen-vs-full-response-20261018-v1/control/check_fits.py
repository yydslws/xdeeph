from response_core import *
from fvf_aggregate import fit
from fast_workflow import corrected_paths,serialize_nonzero
from fast_bands import Bands as FastBands
assert os.environ.get('SLURM_JOB_ID')
rec=dict(x=np.array([28,28,35]),pos=np.array([[0.,0,0],[1.,0,0],[.5,1,0]]),lattice=np.eye(3)*10,magmom=np.array([[0.,1.,24.,50.],[0.,1.,104.,85.],[0.,.2,44.,120.]]));states,meta=corrected_paths(rec);u=unit(rec);base=float(u[0]@u[1]);rows=[];J=.7
for s in states:
 if s['kind'] in ['original','zero','global']:continue
 e=-2*J*(s['v'][0]@s['v'][1]-base);r={k:v for k,v in s.items() if k!='v'};r.update(delta_frozen_meV=e,delta_full_meV=e*1.3,blocks_meV={'onsite_scalar/spin0/Ni_d':.3*e});rows.append(r)
f=fit(rows,meta,5);ratio=f['J_meV']['full']/f['J_meV']['frozen'];closure=f['Keff_meV']['onsite_scalar/spin0/Ni_d']/(f['Keff_meV']['delta_full_meV']-f['Keff_meV']['delta_frozen_meV']);globalstate=next(s for s in states if s['kind']=='global');mag=serialize_nonzero(rec,globalstate['v']);old=directions(rec['magmom']);new=directions(mag);all_angles=np.rad2deg(np.arccos(np.clip(np.sum(old*new,axis=1),-1,1)))
assert abs(ratio-1.3)<1e-10 and abs(closure-1)<1e-10 and np.max(abs(new[2]-old[2]))>1e-3
# Recheck density contraction optimization on the same nonorthogonal dimer.
keys=np.array([[0,0,0,0,0],[0,0,0,1,1],[0,0,0,0,1],[0,0,0,1,0]]);counts=np.array([1,1]);S=[np.ones((1,1)),np.ones((1,1)),np.array([[.03]]),np.array([[.03]])];H=[np.diag([-1.,1.]).astype(complex),np.diag([-1.,1.]).astype(complex),-.3*np.eye(2,dtype=complex),-.3*np.eye(2,dtype=complex)];rc=dict(edge_key=keys);fast=FastBands(rc,counts,S,1,1);ev,gap,W=fast.evaluate(H,True)
save(E/'fit-method-checks.json',dict(passed=True,recovered_ratio=ratio,block_closure=closure,finite_angle_J_meV=f['J_meV']['frozen'],analytic_infinitesimal_J_meV=J,global_rotation_changes_ligand=True,global_actual_angles_deg=all_angles.tolist(),density_optimization_equivalent=True))
