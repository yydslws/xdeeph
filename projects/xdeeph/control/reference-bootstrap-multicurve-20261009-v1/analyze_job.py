from tasklib import *
import h5py
from concurrent.futures import ProcessPoolExecutor
ae=module('energy_functions',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py')
def main(label,profile):
    entry=next(r for r in read(C/'job-plan.json') if r['label']==label);dest=Path(entry['directory'])/profile;job=dest/'job';runtime=read(job/'runtime.json')
    assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    if entry['kind']=='DTR':return dtr(entry,dest,job,runtime)
    if profile=='old-circle':
        old=read(ROOT/'control/energy-validation-20261009-v1/energy-plan.json');records=[dict(r,circle='256-Ni0',structure_id='256',target_Ni=0) for r in old['records']];graph=old['circle_graph']
    else:plan=read(C/'input-plan.json');records=plan['records'];graph=plan['graph']
    index=ae.a.output_index(job,[r['state_id'] for r in records]);assert len(index)==len(records)
    tasks=[(i,r['state_id'],index[r['state_id']]) for i,r in enumerate(records)];eigen=np.empty((len(records),16,936));quality=[];provenance=[]
    with ProcessPoolExecutor(max_workers=4,initializer=ae.initialize_circle,initargs=(graph,)) as pool:
        for i,e,q,p in pool.map(ae.circle_one,tasks):
            eigen[i]=e;quality.append(q);provenance.append(p)
            if i%36==0:print(label,profile,'spectrum',i,'/',len(records),flush=True)
    np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=eigen,k_fractional=ae.POINTS,state_ids=np.array([r['state_id'] for r in records]))
    energyrows=[];summary=[]
    for circle in dict.fromkeys(r['circle'] for r in records):
        indices=[i for i,r in enumerate(records) if r['circle']==circle];assert len(indices)==73
        for sampling,bands in [('Gamma',eigen[indices,:1]),('grid4x4',eigen[indices])]:
            energy=bands[:,:,:288].sum(2).mean(1);gap=bands[:,:,288].min(1)-bands[:,:,287].max(1);assert abs(energy[0]-energy[-1])<1e-9
            a1,a2=amplitudes(energy);c=np.fft.fft(energy[:72]-energy[:72].mean())/72;k=np.rint(np.fft.fftfreq(72)*72).astype(int)
            summary.append(dict(model=label,circle=circle,structure_id=records[indices[0]]['structure_id'],target_Ni=records[indices[0]]['target_Ni'],sampling=sampling,k1_amplitude=a1,k2_amplitude=a2,higher_k_ge3_RMS=float(np.sqrt(np.sum(abs(c[abs(k)>=3])**2))),gap_min=float(gap.min()),gap_max=float(gap.max()),all_angles_gap_positive=bool(np.all(gap>0)),closure_E=float(energy[-1]-energy[0]),energy_unit=UNIT))
            energyrows.extend(dict(model=label,circle=circle,sampling=sampling,theta_deg=i*5,E=float(e),E_centered=float(e-energy[:72].mean()),gap=float(gap[i]),energy_unit=UNIT) for i,e in enumerate(energy))
    write(dest/'energy-curves.csv',energyrows);write(dest/'Fourier.csv',summary);write(dest/'prediction-provenance.csv',provenance);save(dest/'summary.json',dict(results=summary,quality=quality,runtime=runtime,CPU_only=True,energy_unit=UNIT));print('DONE',label,profile,flush=True)
def dtr(entry,dest,job,runtime):
    from evaluation.smoothness import score
    m=read(entry['reference_manifest']);index=ae.a.output_index(job,[r['state_id'] for r in m['combined_records']]);assert len(index)==84
    provenance=[]
    for sid,path in index.items():
        with h5py.File(path) as h:assert h['entries'].dtype==np.dtype('complex128') and np.all(np.isfinite(h['entries'][:]))
        provenance.append(dict(state_id=sid,path=str(path),sha256=sha(path),dtype='complex128'))
    zero={r['state_id']:index[r['state_id']] for r in m['profiles']['zero']['records']};perturb={r['state_id']:index[r['state_id']] for r in m['profiles']['perturbations']['records']};details=[];zeros=[]
    for structure in m['structures']:
        result=score.score_structure(dest,m,entry['label'],structure['structure_id'],zero,perturb);details.extend(result['details']);zeros.extend(result['zero_rows'])
    selected=[r for r in details if r['direction'] in ['tangent_1','tangent_2'] and r['partition']=='full_canonical'];assert len(selected)==8
    result=dict(model=entry['label'],material='CrI3',basis=entry['basis'],stage=entry['stage'],seed=entry['seed'],DTR=float(np.mean([float(r['se']) for r in selected])),metric_version='se-taylor-v1-fp64-x64in',direction_count=8,validation_matrix_MAE=read(Path(entry['directory'])/'model-provenance.json')['validation_mae'],DTR_unit='dimensionless normalized residual',CPU_only=True)
    write(dest/'metrics-detail.csv',details);write(dest/'zero-consistency.csv',zeros);write(dest/'prediction-provenance.csv',provenance);save(dest/'summary.json',dict(result=result,runtime=runtime));print('DTR DONE',json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
