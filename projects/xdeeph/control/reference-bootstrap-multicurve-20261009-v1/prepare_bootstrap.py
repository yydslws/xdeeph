from tasklib import *
import zipfile
def main():
    OUT.mkdir(exist_ok=False)
    prior=ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1'
    protected_files=[ROOT/'HANDOFF.md',ROOT/'AGENTS.md',OLD/'core-state.json',OLD/'fitted-regression-models.json',prior/'magnetic-features-all500.csv',prior/'Ni-neighbor-shell-bonds.csv',ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json',ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz']
    rr=rows(prior/'magnetic-features-all500.csv');ids=[r['structure_id'] for r in rr];ix={s:i for i,s in enumerate(ids)};split=read(protected_files[-2]);tr=np.array([ix[str(s)] for s in split['train']]);y=np.array([float(r['DFT_total_energy']) for r in rr]);assert len(tr)==300
    with np.load(protected_files[-1],allow_pickle=False) as z:assert list(map(str,z['structures']))==ids;mag=z['magmom']
    features=feature_factory();F=features(np.array([to_cartesian(m)[:9] for m in mag]))
    state=read(OLD/'core-state.json');fitcode=module('reference_fit',ROOT/'control/heisenberg-reference-20261009-v1/analyze.py')
    source=ROOT/'results/NiBr2/energy-validation-x64in-20261009-v1/inputs/validation/graph/NiBr2-x64-validation.infer-HSwithM.memory.npz';protected_files.append(source)
    records=[];moments=[];circles=[];graph=OUT/'inputs/graph/NiBr2-multicircle-x64.infer-HSwithM.memory.npz';graph.parent.mkdir(parents=True)
    with zipfile.ZipFile(source) as z:
        sourceids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));si={s:i for i,s in enumerate(sourceids)}
        static={sid:{n.split(':',1)[1]:z.read(n) for n in z.namelist() if n.startswith(f'{si[sid]}:')} for sid in ['265','294']}
        for sid in ['265','294']:
            assert sid in split['validate']
            origin=read_npy(z,f'{si[sid]}:magmom.npy');assert origin.dtype==np.float64 and np.array_equal(origin,mag[ix[sid]])
            for atom in [0,4,8]:
                assert read_npy(z,f'{si[sid]}:x.npy')[atom]==28
                vectors=to_cartesian(origin);_,tangent,_=tangent_basis(vectors[atom]);cm=[];circle_id=f'{sid}-Ni{atom}'
                for i in range(73):
                    m=origin.copy()
                    if i not in [0,72]:
                        changed=vectors.copy();changed[atom]=rotate_in_plane(vectors[atom],tangent,5*i)
                        m[atom,2:4]=from_cartesian(origin,changed)[atom,2:4]
                    assert np.array_equal(m[:,1],origin[:,1]) and np.array_equal(np.delete(m,atom,0),np.delete(origin,atom,0))
                    records.append(dict(state_id=f'{sid}__Ni{atom}-circle-{i:03d}',structure_id=sid,target_Ni=atom,circle=circle_id,theta_deg=5*i,index=len(records)))
                    moments.append(m);cm.append(m)
                assert np.array_equal(cm[0],cm[-1]);circles.append(dict(circle=circle_id,structure_id=sid,target_Ni=atom,tangent_1=tangent.tolist(),moments=cm))
        dynamic={'__num_graphs__.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:structure_num.npy','__info__:all_structure_id.npy'}
        with zipfile.ZipFile(graph,'w',compression=zipfile.ZIP_STORED) as out:
            for n in z.namelist():
                if not n.split(':',1)[0].isdigit() and n not in dynamic:out.writestr(n,z.read(n))
            for n,array in [('__num_graphs__.npy',np.asarray(len(records),dtype=np.int64)),('__info__:structure_num.npy',np.asarray(len(records),dtype=np.int64)),('__info__:node_num_list.npy',np.full(len(records),27,dtype=np.int64)),('__info__:edge_num_list.npy',np.full(len(records),read_npy(z,'0:edge_index.npy').shape[1],dtype=np.int64)),('__info__:all_structure_id.npy',np.array([r['state_id'] for r in records]))]:out.writestr(n,npy_bytes(array))
            for i,(r,m) in enumerate(zip(records,moments)):
                for n,payload in static[r['structure_id']].items():
                    if n=='magmom.npy':payload=npy_bytes(m)
                    if n=='structure_id.npy':payload=npy_bytes(np.asarray(r['state_id']))
                    out.writestr(f'{i}:{n}',payload)
                if i%73==0:print('prepared graph state',i,flush=True)
    oldgraph=Path(read(ROOT/'control/energy-validation-20261009-v1/energy-plan.json')['circle_graph']);protected_files.append(oldgraph)
    with zipfile.ZipFile(oldgraph) as z:oldm=np.array([read_npy(z,f'{i}:magmom.npy') for i in range(73)])
    allcircles=[dict(circle='256-Ni0',structure_id='256',target_Ni=0,moments=oldm)]+circles
    curveF={r['circle']:features(np.array([to_cartesian(m)[:9] for m in r['moments']])) for r in allcircles}
    metadata=[{k:v for k,v in r.items() if k!='moments'} for r in circles]
    save(C/'input-plan.json',dict(graph=str(graph),records=records,circles=metadata,selection='predeclared formal validation 265/294; Ni0/4/8; no outcome-based selection',filling=288,k_grid='equal 4x4',settings='N3 fp64 CPU batch_size=1 float64 magnetic input',energy_unit=UNIT))
    np.savez_compressed(OUT/'circle-magnetic-inputs.npz',moments=np.array([r['moments'] for r in allcircles]),circle=np.array([r['circle'] for r in allcircles]))
    rng=np.random.default_rng(20261010);draws=rng.choice(tr,size=(1000,300),replace=True);np.save(OUT/'bootstrap-training-row-indices.npy',draws)
    samples=[];intervals=[];refrows=[];coefficients={};predcurves=[]
    for ref in REFS:
        print('bootstrap start',ref,flush=True);boot_beta=[];bootamp={circle:[] for circle in curveF}
        for b,train in enumerate(draws):
            _,model=fitcode.fit(F[ref],y,train);beta=np.array(model['coefficients']);boot_beta.append(beta)
            for circle,cf in curveF.items():
                # Fourier of each feature before combining: eliminate large common energy offset.
                fc=np.fft.fft(cf[ref][:72]-cf[ref][:72].mean(0),axis=0)/72
                amp=2*abs(fc[[1,2]]@beta);bootamp[circle].append(amp)
                samples.append(dict(reference=ref,circle=circle,replicate=b,k1_amplitude=float(amp[0]),k2_amplitude=float(amp[1]),energy_unit=UNIT))
        coefficients[ref]=np.array(boot_beta)
        for circle,cf in curveF.items():
            fitted=state['model_designs'][ref];pred=fitcode.predict(cf[ref],fitted);amp=amplitudes(pred);boot=np.array(bootamp[circle]);ci=np.quantile(boot,[.025,.975],axis=0)
            for k in [1,2]:intervals.append(dict(reference=ref,circle=circle,k=k,point_estimate=amp[k-1],bootstrap_95_low=float(ci[0,k-1]),bootstrap_95_high=float(ci[1,k-1]),bootstrap_count=1000,energy_unit=UNIT))
            refrows.append(dict(reference=ref,circle=circle,k1_amplitude=amp[0],k2_amplitude=amp[1],energy_unit=UNIT))
            predcurves.extend(dict(reference=ref,circle=circle,theta_deg=i*5,E=float(e),E_centered=float(e-pred[:72].mean()),energy_unit=UNIT) for i,e in enumerate(pred))
    np.savez_compressed(OUT/'bootstrap-coefficients.npz',**coefficients)
    write(OUT/'bootstrap-amplitude-samples.csv',samples);write(OUT/'reference-amplitude-95CI.csv',intervals);write(OUT/'reference-Fourier-all-seven-circles.csv',refrows);write(OUT/'reference-energy-curves.csv',predcurves)
    comparisons=[]
    for stat in rows(OLD/'all-curve-Fourier.csv'):
        if stat['kind']=='regression':continue
        for ref in REFS:
            ci=next(r for r in intervals if r['reference']==ref and r['circle']=='256-Ni0' and r['k']==1);k1=float(stat['k1_amplitude'])
            comparisons.append(dict(reference=ref,circle='256-Ni0',model=stat['model'],k1_amplitude=k1,reference_k1_low=ci['bootstrap_95_low'],reference_k1_high=ci['bootstrap_95_high'],inside_reference_95CI=ci['bootstrap_95_low']<=k1<=ci['bootstrap_95_high'],energy_unit=UNIT))
    write(OUT/'original-circle-k1-CI-membership.csv',comparisons)
    hashes={str(p):sha(p) for p in protected_files+[OLD/'all-curve-Fourier.csv']};save(C/'protected-source-hashes.json',hashes)
    save(OUT/'bootstrap-definition.json',dict(replicates=1000,seed=20261010,resample_unit='300 train structures sampled iid with replacement',shared_draws_across_model_forms=True,model_forms=REFS,confidence_interval='pointwise percentile 2.5/97.5%; conditional on fixed selected model terms; excludes model-form uncertainty, DFT label uncertainty and neural seed uncertainty',validation_used_for_fit=False,energy_unit=UNIT))
    print('BOOTSTRAP COMPLETE',json.dumps([r for r in intervals if r['circle']=='256-Ni0'],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
