"""Read-only reuse of saved projections, sensitivities and correction results.

No inference, eigensolve, fitting of new correction models, or source edits.
The c_s S removal is a DFT-label diagnostic, not an approved energy alignment.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

R = Path('/share/lws/projects/xdeeph')
E = Path(__file__).resolve().parents[1]
NI = R/'experiments/ni3d-onsite-shift-20261012-v1'
OSC = R/'experiments/onsite-shift-correction-20261017-v1'
sys.path.insert(0, str(OSC/'control/deps'))
from sklearn.model_selection import GroupKFold
M = R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
sys.path.insert(0, str(R/'control/robust-implied-exchange-20261010-v1'))
from regression import regress, DELTA

HASHES = {}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def protect(p):
    p = Path(p)
    HASHES.setdefault(str(p), sha(p))
    return p
def js(p):
    return json.loads(protect(p).read_text())
def arrays(p):
    with np.load(protect(p), allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}
def csvout(name, rows):
    with (E/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def jfit(x, y):
    return -regress(x, y, huber=True)[0][..., 0, :]/27
def common_fit(x, total, bins):
    if x.ndim == 2:
        x=x[None]; total=total[None]; bins=bins[None]
    b, a, info = regress(x, total[..., None], huber=True)
    res=total-np.einsum('bni,bi->bn', x, b[:, :, 0])-a[:, 0, None]
    w=np.minimum(1, DELTA*np.array(info['scale'])[:, 0, None]/np.maximum(abs(res), 1e-30))
    d=np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=-1)
    lhs=np.einsum('bni,bn,bnj->bij', d,w,d)
    rhs=np.einsum('bni,bn,bnt->bit', d,w,bins)
    return -np.linalg.solve(lhs,rhs)[:, 1]/27
def ci(a):
    return np.quantile(a, [.025, .975], axis=0)

protect(R/'control/robust-implied-exchange-20261010-v1/regression.py')
ref=arrays(M/'reference.npz'); x=ref['X']; ids=ref['structures'].astype(str)
ev=np.load(protect(M/'DFT-training-occupied-eigenvalues.npy'))
dft=ev[:, :, 108:288].sum(2).mean(1)
draws=np.load(protect(NI/'bootstrap-structure-indices.npy'))
summary=[]; atomrows=[]; energyrows=[]; residuals=[]; allc=[]
for model in js(NI/'models.json'):
    name=model['id']; p=NI/'retry2/models'/name
    z=arrays(p/'statistics.npz'); g=js(p/'global-gauge.json')
    assert np.array_equal(z['structures'].astype(str), ids)
    c=z['global_c_per_structure']; centered=c-g['c']
    assert np.max(abs(z['global_sensitivity']-180)) < 1e-8
    ni_gauge=[]; br_gauge=[]; ni_scalar=[]; br_scalar=[]; rawni=[]; rawbr=[]
    for i,sid in enumerate(ids):
        a=arrays(p/'onsite'/f'{sid}.npz')
        gauge_parts={}; scalar_parts={}; coeffs={}
        for el,ovkey in [('Ni','Ni_Sdd'), ('Br','Br_Spp')]:
            ov=a[ovkey]; n=ov.shape[-1]
            sp=np.zeros((len(ov),2*n,2*n), complex)
            sp[:, :n, :n]=ov; sp[:, n:, n:]=ov
            sens=a[el+'_sensitivity']
            delta=a[el+'_model']-a[el+'_DFT']
            h0=(delta[:, :n, :n]+delta[:, n:, n:])/2
            coeff=np.real(np.sum(ov.conj()*h0,axis=(1,2)))/np.sum(abs(ov)**2,axis=(1,2))
            coeffs[el]=coeff
            response=np.real(np.sum(sens*sp,axis=(1,2)))
            gauge_parts[el]=centered[i]*response.sum()
            scalar_parts[el]=np.sum((coeff-g['c'])*response)
            if el=='Ni':
                assert np.max(abs(coeff-g['c']-z['a'][i]))<1e-10
            for atom,cc in zip(a[el+'_atom'],coeff):
                atomrows.append(dict(model=name,structure=sid,element=el,atom=int(atom),
                    scalar_error=float(cc),common_c=float(c[i]),selective_residual=float(cc-c[i])))
        ni_gauge.append(gauge_parts['Ni']); br_gauge.append(gauge_parts['Br'])
        ni_scalar.append(scalar_parts['Ni']); br_scalar.append(scalar_parts['Br'])
        rawni.append(coeffs['Ni']); rawbr.append(coeffs['Br'])
        energyrows.append(dict(model=name,structure=sid,c=float(c[i]),
            common_energy=float(180*centered[i]),total_first_order=float(z['total'][i])))
    ni_gauge=np.array(ni_gauge); br_gauge=np.array(br_gauge)
    ni_scalar=np.array(ni_scalar); br_scalar=np.array(br_scalar)
    assert np.max(abs(ni_scalar-z['a_b_c'][:,0]))<1e-9
    common=180*centered
    bins=np.c_[z['total'],common,z['total']-common,ni_scalar,ni_scalar-ni_gauge,
        br_scalar,br_scalar-br_gauge,ni_gauge,br_gauge,common-ni_gauge-br_gauge]
    names=['total','common_cS','residual','Ni_scalar','Ni_scalar_residual',
           'Br_scalar','Br_scalar_residual','Ni_common_part','Br_common_part','other_common_part']
    fit=common_fit(x,z['total'],bins)[0]
    assert abs(fit[0]-fit[1]-fit[2])<1e-10
    bs=np.concatenate([common_fit(x[q],z['total'][q],bins[q]) for q in np.array_split(draws,80)])
    for k,key in enumerate(names):
        lo,hi=ci(bs[:,k]); residuals.append(dict(model=name,component=key,J=float(fit[k]),CI95_low=float(lo),CI95_high=float(hi)))
    # Exact identity: H-c_s S shifts each eigenvalue by -c_s. No new eigensolve.
    yy=np.c_[dft,z['energies'][:,0],z['energies'][:,0]-common]
    jj=jfit(x,yy)[0]; exactbs=np.concatenate([jfit(x[q],yy[q]) for q in np.array_split(draws,80)])
    ratios=exactbs[:,1:]/exactbs[:,0,None]; rlo,rhi=ci(ratios)
    flo,fhi=ci(bs[:,1]/bs[:,0])
    rawni=np.array(rawni); rawbr=np.array(rawbr)
    summary.append(dict(model=name,structures=len(ids),common_c_std=float(c.std(ddof=1)),
        common_J_fraction=float(fit[1]/fit[0]),fraction_CI95_low=float(flo),fraction_CI95_high=float(fhi),
        baseline_ratio=float(jj[1]/jj[0]),baseline_CI95_low=float(rlo[0]),baseline_CI95_high=float(rhi[0]),
        projected_oracle_ratio=float(jj[2]/jj[0]),projected_CI95_low=float(rlo[1]),projected_CI95_high=float(rhi[1]),
        Ni_scalar_std=float(rawni.std(ddof=1)),Ni_selective_std=float((rawni-c[:,None]).std(ddof=1)),
        Br_scalar_std=float(rawbr.std(ddof=1)),Br_selective_std=float((rawbr-c[:,None]).std(ddof=1))))
    allc.append(c)
    print(name, summary[-1], flush=True)
csvout('common-reference-summary.csv',summary)
csvout('common-reference-contributions.csv',residuals)
csvout('scalar-errors-by-atom.csv',atomrows)
csvout('common-reference-by-structure.csv',energyrows)
np.savez_compressed(E/'common-reference-seed-correlations.npz',models=np.array([m['id'] for m in js(NI/'models.json')]),correlation=np.corrcoef(allc))

# Verify v1 completion against actual compact products and protected splits.
done=js(OSC/'completion.json'); assert done['done'] and done['models_completed']==10
audit=[]; baselines=[]; geometry=[]
for model in js(OSC/'control/models.json'):
    name=model['id']; material=model['material']; p=OSC/'models'/name
    split=js(model['split']); files=sorted((p/'validation').glob('*.npz'))
    seen=[]
    for f in files:
        a=arrays(f); seen.append(str(a['structure']))
        assert a['energies'].shape==(7,) and np.isfinite(a['energies']).all()
    assert set(seen)==set(map(str,split['validate']))
    assert not set(seen)&set(map(str,split['train']))
    audit.append(dict(model=name,validation_count=len(seen),full_pass=done['per_model_pass'][name],oracle_pass=done['oracle_per_model_pass'][name]))
    tr={str(i).split('_')[0] for i in split['train']}; va={str(i).split('_')[0] for i in split['validate']}
    geometry.append(dict(model=name,train_geometries=len(tr),validation_geometries=len(va),shared_geometry_prefixes=len(tr&va)))
    cv=arrays(p/'learning/cv-predictions.npz'); learning=js(p/'learning/learning.json')
    for cat in sorted(set(cv['categories'].astype(str))):
        m=cv['categories'].astype(str)==cat; y=cv['y'][m]; groups=cv['groups'][m]; pred=np.empty(len(y))
        for ti,vi in GroupKFold(5).split(y,y,groups):pred[vi]=y[ti].mean()
        r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
        row=learning['full'][cat]
        baselines.append(dict(model=name,category=cat,constant_OOF_R2=float(r2),
            full_nested_R2=row['nested_CV_R2'],selected=row['selected'],**{k+'_nested_R2':v for k,v in row['candidate_nested_CV_R2'].items()}))
csvout('v1-completion-audit.csv',audit); csvout('simple-baselines.csv',baselines); csvout('split-geometry-overlap.csv',geometry)
assert all(sha(p)==v for p,v in HASHES.items())
(E/'sources-sha256.json').write_text(json.dumps(HASHES,indent=2)+'\n')
(E/'completion.json').write_text(json.dumps(dict(done=True,source_files=len(HASHES),all_sources_unchanged=True,
    inference=False,eigensolve=False,training=False,bootstrap_replicates=len(draws),
    note='New common c_s S diagnostic uses 300 training structures; not a deployable correction or physical energy-reference proof.'),indent=2)+'\n')
