"""CPU generalized spectra and native-unit energy Fourier analysis."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''; os.environ['JAX_PLATFORMS']='cpu'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json, zipfile, csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from evaluation import physical_consistency as pc
from evaluation.directional_benchmark_inputs import read_npy
from evaluation import a3_fp64 as a

ROOT=pc.ROOT; OUT=ROOT/'results/NiBr2/physical-scale-fp64-20261009'

def solve_state(task):
    i,sid,path,keys,counts,lattice,points,sblocks=task
    with a.h5py.File(path) as h: assert str(h['entries'].dtype)=='complex128'
    hb=pc.read_hdf5_blocks(path,keys,counts)
    hk,sk,checks=pc.assemble_bloch(hb,keys,counts,lattice,points,sblocks)
    values=[];quality=[]
    for h,s in zip(hk,sk):
        solved=pc.solve_generalized(h,s); values.append(solved['eigenvalues']); quality.append(solved['metrics'])
    return values,quality,{'state_id':str(sid),'path':str(path),'sha256':a.file_sha256(path)}

def analyze(stage):
    source=a.read(OUT/'G96-short/manifest.json')['source']; graph=Path(source['graph'])
    folder=OUT/'G96-short/job' if stage=='short' else ROOT/'results/NiBr2/s2-jitter-n3-fp64-v1/capacity-scan-gaussian-n96-long/256/jobs/full'
    runtime=a.read(folder/'runtime.json'); assert runtime['jax_enable_x64'] and runtime['environment']['JAX_ENABLE_X64']=='1'
    config=a.tomllib.loads((folder/'config.toml').read_text()); assert config['system']['float_type']=='fp64' and config['data']['dataloader']['batch_size']==1
    with zipfile.ZipFile(graph) as z:
        ids=read_npy(z,'__info__:all_structure_id.npy'); keys=read_npy(z,'0:edge_key.npy'); lattice=read_npy(z,'0:lattice.npy')
        mapping=np.load(__import__('io').BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
        counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in read_npy(z,'0:x.npy')])
        common=int(read_npy(z,'__info__:common_orbital_num.npy'))
        sblocks=pc.decode_spatial_overlap(read_npy(z,'0:overlap.npy'),keys,counts,common)
        for i in range(len(ids)):
            for field in ('edge_key','lattice','overlap','x'):
                assert z.read(f'{i}:{field}.npy')==z.read(f'0:{field}.npy')
    files=a.output_index(folder,[str(x) for x in ids]); assert len(files)==73
    points=np.array([[i/4,j/4,0.] for i in range(4) for j in range(4)])
    eigen=[]; quality=[]; provenance=[]
    tasks=[(i,sid,files[str(sid)],keys,counts,lattice,points,sblocks) for i,sid in enumerate(ids)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(values,metrics,raw) in enumerate(pool.map(solve_state,tasks)):
            eigen.append(values);quality.extend(metrics);provenance.append(raw)
            print(stage,i,flush=True)
    eigen=np.array(eigen); dest=OUT/('G96-'+stage);dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=eigen,k_fractional=points,theta_deg=np.arange(73)*5)
    a.save_json(dest/'prediction-provenance.json',provenance)
    summaries=[]
    for label,bands in [('Gamma',eigen[:,0:1]),('grid4x4',eigen)]:
        # Maximum indirect gap over sampled k; Gamma reduces to adjacent gap.
        gaps=bands[:,:,1:].min(axis=1)-bands[:,:,:-1].max(axis=1)
        fill=np.argmax(gaps,axis=1)+1
        rows=[]; bandrows=[]
        for i,(b,n) in enumerate(zip(bands,fill)):
            energies=b[:,:n].sum(axis=1); mean=float(energies.mean())
            rows.append({'theta_deg':i*5,'inferred_filling':int(n),'maximum_gap_native':float(gaps[i,n-1]),'E_native':mean,'lower_gap_edge_native':float(b[:,n-1].max()),'upper_gap_edge_native':float(b[:,n].min())})
            for ki,kv in enumerate(points[:1] if label=='Gamma' else points):
                for band in range(max(0,n-3),min(b.shape[1],n+3)):
                    bandrows.append({'theta_deg':i*5,'kx':float(kv[0]),'ky':float(kv[1]),'band_1based':band+1,'eigenvalue_native':float(b[ki,band])})
        a.write_csv(dest/f'{label}-energy.csv',rows);a.write_csv(dest/f'{label}-near-gap-bands.csv',bandrows)
        energy=np.array([r['E_native'] for r in rows[:72]]); centered=energy-energy.mean()
        coeff=np.fft.fft(centered)/72; k=np.fft.fftfreq(72)*72
        high=float(np.sqrt(np.sum(abs(coeff[np.abs(k)>=10])**2)))
        low=float(np.sqrt(np.sum(abs(coeff[(abs(k)>0)&(abs(k)<=2)])**2)))
        a.write_csv(dest/f'{label}-fourier.csv',[{'k':int(round(kk)),'real':float(c.real),'imag':float(c.imag),'abs_coefficient_native':float(abs(c))} for kk,c in zip(k,coeff)])
        summaries.append({'sampling':label,'inferred_fillings':sorted(set(map(int,fill))),'E_mean_native':float(energy.mean()),'k0_mean_native':float(energy.mean()),'k1_amplitude_native':float(2*abs(coeff[1])),'k2_amplitude_native':float(2*abs(coeff[2])),'low_k1to2_rms_native':low,'high_absk_ge10_rms_native':high,'high_over_low':high/low if low else None,'closure_E_native':rows[-1]['E_native']-rows[0]['E_native'],'gap_range_native':[float(gaps[np.arange(73),fill-1].min()),float(gaps[np.arange(73),fill-1].max())]})
    summary={'stage':stage,'energy_unit':'native H units (conversion unknown)','grid':'fractional (i/4,j/4,0), i,j=0..3; equal k weight','filling_rule':'argmax_n [min_k epsilon_(n+1)-max_k epsilon_n], inferred filling; no assumed electron count','fourier':'72 distinct 5-degree angles, closure excluded; amplitudes=2|c_k| for k>0; high RMS=sqrt(sum_|k|>=10 |c_k|^2); k0 is signed energy mean','summaries':summaries,'max_backward_error':max(q['max_normwise_backward_error_frobenius'] for q in quality),'max_S_orthogonality_abs':max(q['S_orthogonality_max_abs'] for q in quality),'minimum_S_eigenvalue':min(q['S_min_eigenvalue'] for q in quality),'source_graph_sha256':a.file_sha256(graph),'runtime':runtime}
    assert summary['max_backward_error']<1e-8 and summary['max_S_orthogonality_abs']<1e-6
    a.save_json(dest/'physical-summary.json',summary);print(json.dumps(summaries),flush=True)

if __name__=='__main__': analyze(sys.argv[1])
