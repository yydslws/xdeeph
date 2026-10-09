from audit_support import *
import zipfile,io
import numpy as np
P=plan();dest=OUT/'dft';records=P['all_structures'];n=500
values=np.empty((n,9,4,2));imag=np.empty_like(values);targets=['129','243','470','181'];allhashes=[];invariants={};moments=[]
with zipfile.ZipFile(P['source']) as z:
    keys=read_npy(z,'0:edge_key.npy');x=read_npy(z,'0:x.npy');assert np.array_equal(np.flatnonzero(x==28),np.arange(9));common=int(read_npy(z,'__info__:common_orbital_num.npy'))
    onsite=[next(i for i,k in enumerate(keys) if np.array_equal(k,[0,0,0,a,a])) for a in range(9)]
    for r in records:
        i=r['source_index'];payload=z.read(f'{i}:label.npy');label=np.load(io.BytesIO(payload),allow_pickle=False).reshape(len(keys),2,2,common,common)
        allhashes.append(dict(structure_id=r['structure_id'],label_sha256=hashlib.sha256(payload).hexdigest()))
        for a,e in enumerate(onsite):
            for oi,o in enumerate([0,3,4,5]):
                for spin in range(2):values[i,a,oi,spin]=label[e,spin,spin,o,o].real;imag[i,a,oi,spin]=label[e,spin,spin,o,o].imag
        moments.append(read_npy(z,f'{i}:magmom.npy').astype(np.float64))
        for field in ['lattice','pos','x','edge_key','shape_mask','overlap']:
            payload=z.read(f'{i}:{field}.npy');h=hashlib.sha256(payload).hexdigest()
            if field not in invariants:invariants[field]=h
            assert h==invariants[field],(r['structure_id'],field)
        if i%50==0:print('DFT labels',i,flush=True)
assert np.isfinite(values).all() and np.max(abs(imag))<1e-5
np.savez_compressed(dest/'onsite-diagonals.npz',values=values,imaginary_parts=imag,structures=np.asarray([r['structure_id'] for r in records]),spatial_indices=np.array([0,3,4,5]),magmom=np.array(moments))
med=np.median(values,axis=0);std=np.std(values,axis=0,ddof=1);assert np.all(std>0)
rows=[];targetrows=[];stats=[]
for a in range(9):
    for oi,o in enumerate([0,3,4,5]):
        for spin in range(2):
            v=values[:,a,oi,spin];stats.append(dict(Ni_atom_0based=a,spatial_index=o,spin=spin,median=float(med[a,oi,spin]),sample_standard_deviation=float(std[a,oi,spin]),min=float(v.min()),p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95)),max=float(v.max()),energy_unit=UNIT))
for i,r in enumerate(records):
    for a in range(9):
        for oi,o in enumerate([0,3,4,5]):
            for spin in range(2):
                v=float(values[i,a,oi,spin]);rr=dict(structure_id=r['structure_id'],partition=r['partition'],Ni_atom_0based=a,spatial_index=o,spin=spin,DFT_onsite_diagonal=v,median=float(med[a,oi,spin]),sample_standard_deviation=float(std[a,oi,spin]),deviation_from_median=float(v-med[a,oi,spin]),deviation_in_std=float((v-med[a,oi,spin])/std[a,oi,spin]),energy_unit=UNIT)
                rows.append(rr)
                if r['structure_id'] in targets:targetrows.append(rr)
write(dest/'onsite-all500.csv',rows);write(dest/'onsite-target-deviations.csv',targetrows);write(dest/'onsite-channel-distributions.csv',stats)
save(dest/'source-label-hashes.json',allhashes);save(dest/'geometry-overlap-invariance.json',dict(all500_invariant=True,field_hashes=invariants,maximum_diagonal_imaginary_abs=float(abs(imag).max()),std_definition='sample standard deviation ddof=1 per atom/spatial orbital/spin across500; z=(value-median)/std'))
# Magnetic comparison for129,181,265 against ALL300 original training structures.
membership={r['structure_id']:r for r in records};ix={r['structure_id']:r['source_index'] for r in records};trainids=[str(s) for s in load(P['split'])['train']]
mag=np.array(moments);train=mag[[ix[s] for s in trainids]];tu=np.array([to_cartesian(m) for m in train]);tu/=np.linalg.norm(tu,axis=2)[:,:,None]
mrows=[];mpairs=[];summaries=[]
for sid in ['129','181','265']:
    m=mag[ix[sid]];u=to_cartesian(m);u/=np.linalg.norm(u,axis=1)[:,None]
    angles=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(tu[:,:9],u[None,:9]),axis=2),np.einsum('tai,ai->ta',tu[:,:9],u[:9])))
    ma=angles.mean(axis=1);mx=angles.max(axis=1);near=int(np.argmin(ma));minimax=int(np.argmin(mx))
    for a in range(9):
        v=train[:,a,1];q=np.quantile(v,[0,.05,.25,.5,.75,.95,1]);val=float(m[a,1]);rank=float((np.sum(v<val)+.5*np.sum(v==val))/300*100)
        mrows.append(dict(structure_id=sid,Ni_atom_0based=a,magnitude=val,training_percentile_rank=rank,training_min=float(q[0]),training_p05=float(q[1]),training_p25=float(q[2]),training_median=float(q[3]),training_p75=float(q[4]),training_p95=float(q[5]),training_max=float(q[6]),angle_to_nearest_mean_config_deg=float(angles[near,a]),nearest_mean_config=trainids[near]))
    for i,s in enumerate(trainids):mpairs.append(dict(structure_id=sid,training_structure=s,Ni_mean_angle_deg=float(ma[i]),Ni_max_angle_deg=float(mx[i])))
    summaries.append(dict(structure_id=sid,nearest_training_structure=trainids[near],nearest_mean_angle_deg=float(ma[near]),same_nearest_config_max_angle_deg=float(mx[near]),minimax_training_structure=trainids[minimax],minimax_max_angle_deg=float(mx[minimax]),Ni_magnitude_outside_training_minmax_count=int(sum(m[a,1]<train[:,a,1].min() or m[a,1]>train[:,a,1].max() for a in range(9)))))
write(OUT/'magnetic-129-181-265.csv',mrows);write(OUT/'magnetic-config-vs-all300-training.csv',mpairs)
save(OUT/'magnetic-summary.json',dict(training_count=300,definition='nearest config minimizes mean atom-matched Ni direction angle; its maximum angle is from SAME config; no global spin alignment; also report minimax',results=summaries))
print('DFT onsite and magnetic audit complete',flush=True)
