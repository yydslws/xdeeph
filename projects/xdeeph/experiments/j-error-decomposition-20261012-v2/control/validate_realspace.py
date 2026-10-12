from tasklib import *
import sensitivity_core as core
from scipy import linalg
core.initialize();g=core.G;sid=g['inp']['train'][0];label=core.w.npy(g['z'],f'{g["ix"][sid]}:label.npy');hb=core.pc.decode_graph_labels(label,g['shape'],g['keys'],g['counts'],g['common']);hk,_,_=core.pc.assemble_bloch(hb,g['keys'],g['counts'],g['lat'],g['points'])
rng=np.random.default_rng(20261012);lookup={tuple(k):i for i,k in enumerate(g['keys'])};blocks=[None]*len(hb)
for i,key in enumerate(g['keys']):
 if blocks[i] is not None:continue
 rev=tuple([-int(v) for v in key[:3]]+[int(key[4]),int(key[3])]);j=lookup[rev];d=rng.normal(size=hb[i].shape)+1j*rng.normal(size=hb[i].shape)
 if j==i:d=(d+d.conj().T)/2
 blocks[i]=d;blocks[j]=d.conj().T
# Frobenius upper bound normalized to one; preserves every conjugate edge pair.
dk,_,_=core.pc.assemble_bloch(blocks,g['keys'],g['counts'],g['lat'],g['points']);norm=max(np.linalg.norm(d,'fro') for d in dk);blocks=[d/norm for d in blocks];dk=dk/norm;delta=np.concatenate([d.ravel() for d in blocks]);sens=np.load(E/'sensitivities'/f'{sid}.npy');linear=(sens*delta).sum();assert abs(linear.imag)<1e-10;linear=float(linear.real);e0=float(g['ev'][0,:,108:288].sum(1).mean());tests=[]
for amp in [1e-3,3e-4,1e-4,3e-5,1e-5]:
 ee=[linalg.eigh((h+h.conj().T)/2+amp*d,s,subset_by_index=[108,287],eigvals_only=True,driver='gvx',check_finite=False).sum() for h,d,s in zip(hk,dk,g['sk'])];exact=float(np.mean(ee)-e0);err=exact-amp*linear;tests.append(dict(structure_id=sid,k_points=16,amplitude=amp,perturbation_max_Bloch_Frobenius_norm=amp,exact_energy_change=exact,first_order_change=amp*linear,remainder=err,abs_remainder=abs(err),remainder_over_amplitude_squared=err/amp**2));print(tests[-1],flush=True)
csvout(E/'numerical-validation-realspace.csv',tests);slope=float(np.polyfit(np.log([r['amplitude'] for r in tests[:3]]),np.log([max(r['abs_remainder'],1e-30) for r in tests[:3]]),1)[0]);save(E/'numerical-validation-summary.json',dict(structure_id=sid,k_points=16,random_seed=20261012,perturbation='random complex entries, reverse lattice/atom-pair conjugacy; normalized maximum Bloch Frobenius norm=1',sensitivity_contraction='new saved real-space sensitivity, all directed physical spinor entries',loglog_slope_first_three=slope,quadratic_verified=bool(1.8<slope<2.2)))
assert 1.8<slope<2.2,('二阶收敛验证失败',slope)
