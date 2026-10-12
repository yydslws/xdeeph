from onsite_lib import *
import worker as w
from scipy import linalg
import tempfile,h5py,shutil
w.init();g=w.G;sid=g['inp']['train'][0];si=g['ix'][sid];label=w.s.w.npy(g['z'],f'{si}:label.npy').ravel()[g['perm']].astype(np.complex128)
se=np.load(V/'sensitivities'/f'{sid}.npy');global_sum=(se*w.SFLAT).sum();assert abs(global_sum-180)<1e-8
w.SCALAR=0
ov=next(b['overlap'] for b in g['onsite'] if b['element']==28)
a=.003;relative=np.diag([.002,-.001,-.001,0,0]);off=np.zeros((5,5),complex);off[0,1]=.001j;off[1,0]=-.001j
h=a*ov+relative+off;d=linalg.block_diag(h,h);coef,parts=w.split_ni(d,np.zeros_like(d),ov)
assert abs(coef-a)<1e-12 and max(abs(parts[0]-a*ov).ravel())<1e-12 and max(abs(parts[1]-relative).ravel())<1e-12 and max(abs(parts[2]-off).ravel())<1e-12
# Exact corrections path on a DFT synthetic prediction tests all five operations
# using real overlap, all 16 k points, and v2's actual generalized solver.
scratch=Path(tempfile.mkdtemp(prefix='ni-onsite-validate-',dir='/tmp'));w.DEST=E/'validation';w.DEST.mkdir(exist_ok=True);(w.DEST/'structures').mkdir(exist_ok=True);p=scratch/'DFT.h5';w.PRED={sid:p}
with h5py.File(p,'w') as f:
 f['entries']=label;f['atom_pairs']=g['keys'];f['chunk_boundaries']=g['boundaries']
r=w.extract(0);w.CONST=np.zeros(300);z=w.corrected_one(0);reference=g['ev'][0,:,108:288].sum(1).mean()
err=float(max(abs(z['energies']-reference)));assert err<2e-7,(z['energies'],reference)
assert max(abs(z['a']))<1e-12 and max(abs(z['parts']))<1e-12
# Compare shared-weight implementation to v2 on real saved total/bin data.
old=np.load(V/'models/NiBr2-G96-long/binned-statistics.npz');x=np.load(M/'reference.npz')['X'];lin,cc=contribution(x,old['total_first_order'],old['position_contribution']);assert abs(cc.sum()-lin)<1e-8
save(E/'validation-completion.json',dict(done=True,global_overlap_sensitivity=float(global_sum.real),global_overlap_sensitivity_imag=float(global_sum.imag),Ni_Sdd_identity_max_abs=g['Ni_Sdd_identity_max_abs'],synthetic_abc_reconstructed=True,DFT_all_five_exact_corrections_max_energy_difference=err,shared_weight_closure=float(abs(cc.sum()-lin)),CPU_only=True,cpus=4))
shutil.rmtree(scratch)
print('SCIENTIFIC VALIDATION PASSED',flush=True)
