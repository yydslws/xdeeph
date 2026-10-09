"""Read-only sources, CPU fixed-filling energy and per-band validation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,zipfile,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py
from scipy import linalg
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-validation-20261009-v1';sys.path.insert(0,str(ROOT/'code'))
from evaluation import physical_consistency as pc
from evaluation import a3_fp64 as a
from evaluation.directional_benchmark_inputs import read_npy
PLAN=C/'energy-plan.json'
POINTS=np.array([[i/4,j/4,0.] for i in range(4) for j in range(4)])

def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def write(p,rows):a.write_csv(p,rows)
def plan():return json.loads(PLAN.read_text())
def model(run):return next(m for m in plan()['models'] if m['run_id']==run)
def geometry(graph,index=0):
    with zipfile.ZipFile(graph) as z:
        keys=read_npy(z,f'{index}:edge_key.npy');lattice=read_npy(z,f'{index}:lattice.npy')
        mapping=np.load(__import__('io').BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
        counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in read_npy(z,f'{index}:x.npy')])
        common=int(read_npy(z,'__info__:common_orbital_num.npy'))
        shape=read_npy(z,f'{index}:shape_mask.npy');mask=read_npy(z,f'{index}:mask.npy');label=read_npy(z,f'{index}:label.npy')
        sb=pc.decode_spatial_overlap(read_npy(z,f'{index}:overlap.npy'),keys,counts,common)
        hb=pc.decode_graph_labels(label,shape,keys,counts,common)
    _,sk,checks=pc.assemble_bloch(hb,keys,counts,lattice,POINTS,sb)
    minimum=min(float(linalg.eigvalsh(s,subset_by_index=[0,0],check_finite=False)[0]) for s in sk);assert minimum>0
    return keys,counts,lattice,sk,hb,common,shape,mask,label,minimum

def eigens(hb,g,verify=False):
    keys,counts,lat,sk=g[:4];hk,_,checks=pc.assemble_bloch(hb,keys,counts,lat,POINTS)
    values=np.array([linalg.eigh((h+h.conj().T)/2,(s+s.conj().T)/2,eigvals_only=True,check_finite=False,driver='gvd') for h,s in zip(hk,sk)])
    assert values.shape==(16,936) and np.isfinite(values).all() and np.all(np.diff(values,axis=-1)>=0)
    quality={'maximum_H_nonhermitian_abs':max(c['max_abs'] for c in checks['H_k']),'minimum_S_eigenvalue':g[-1]}
    if verify:
        q=pc.solve_generalized(hk[0],sk[0]);assert np.allclose(q['eigenvalues'],values[0],rtol=0,atol=1e-10)
        quality.update(q['metrics']);assert q['metrics']['max_normwise_backward_error_frobenius']<1e-8 and q['metrics']['S_orthogonality_max_abs']<1e-6
    return values,quality

def stats(bands):
    return {'E':float(bands[:,:288].sum(axis=1).mean()),'lower':float(bands[:,287].max()),'upper':float(bands[:,288].min()),'gap':float(bands[:,288].min()-bands[:,287].max())}

_CG=None

def initialize_circle(graph):
    global _CG
    _CG=geometry(graph)

def circle_one(task):
    i,sid,path=task;g=_CG
    with h5py.File(path) as h:assert h['entries'].dtype==np.dtype('complex128')
    hb=pc.read_hdf5_blocks(path,g[0],g[1]);values,q=eigens(hb,g,verify=i==0)
    return i,values,q,{'state_id':sid,'path':str(path),'sha256':a.file_sha256(path)}

def circle(run):
    p=plan();m=model(run);job=Path(m['jobs']['circle']['directory']);dest=job.parent
    assert not (dest/'summary.json').exists()
    runtime=a.read(job/'runtime.json');assert runtime['jax_enable_x64'] and all(any(kind in d.lower() for kind in ('cuda','gpu','cpu')) for d in runtime['devices'])
    index=a.output_index(job,[r['state_id'] for r in p['records']]);assert len(index)==73
    tasks=[(i,r['state_id'],index[r['state_id']]) for i,r in enumerate(p['records'])]
    eigen=np.empty((73,16,936));qs=[];provenance=[]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize_circle,initargs=(p['circle_graph'],)) as pool:
        for i,e,q,raw in pool.map(circle_one,tasks):
            eigen[i]=e;qs.append(q);provenance.append(raw);print(m['label'],'circle',i,flush=True)
    np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=eigen,k_fractional=POINTS,theta_deg=np.arange(73)*5)
    results=[];fourier=[]
    for sampling,bands in [('Gamma',eigen[:,:1]),('grid4x4',eigen)]:
        energies=bands[:,:,:288].sum(axis=2).mean(axis=1);gap=bands[:,:,288].min(axis=1)-bands[:,:,287].max(axis=1)
        centered=energies[:72]-energies[:72].mean();coeff=np.fft.fft(centered)/72;k=np.rint(np.fft.fftfreq(72)*72).astype(int)
        direct=np.array([np.mean(centered*np.exp(-1j*kk*np.arange(72)*2*np.pi/72)) for kk in k]);assert np.allclose(coeff,direct,rtol=1e-8,atol=1e-12)
        assert np.isclose(np.sum(abs(coeff)**2),np.mean(centered**2),rtol=1e-10)
        rows=[{'theta_deg':i*5,'filling':288,'E':float(e),'E_centered':float(e-energies[:72].mean()),'lower_gap_edge':float(bands[i,:,287].max()),'upper_gap_edge':float(bands[i,:,288].min()),'gap':float(gap[i]),'gap_positive':bool(gap[i]>0)} for i,e in enumerate(energies)]
        write(dest/(sampling+'-energy.csv'),rows)
        write(dest/(sampling+'-fourier.csv'),[{'k':int(kk),'real':float(c.real),'imag':float(c.imag),'amplitude':float(2*abs(c))} for kk,c in zip(k,coeff)])
        results.append({'label':m['label'],'run_id':run,'stage':m['formal_row']['stage'],'sampling':sampling,'validation_mae':float(m['formal_row']['validation_mae']),'E_mean':float(energies[:72].mean()),'k1_amplitude':float(2*abs(coeff[1])),'k2_amplitude':float(2*abs(coeff[2])),'high_absk_ge10_rms':float(np.sqrt(np.sum(abs(coeff[abs(k)>=10])**2))),'higher_absk_ge3_rms':float(np.sqrt(np.sum(abs(coeff[abs(k)>=3])**2))),'gap_min':float(gap.min()),'gap_max':float(gap.max()),'all_angles_gap_positive':bool(np.all(gap>0)),'closure_E':float(energies[-1]-energies[0]),'peak_to_peak':float(np.ptp(energies[:72]))})
    write(dest/'prediction-provenance.csv',provenance)
    save(dest/'summary.json',{'results':results,'quality':qs,'runtime':runtime,'energy_unit':p['energy_unit']})

def mask_audit(hb,g):
    counts,common,shape,mask,label=g[1],g[5],g[6],g[7],g[8]
    pred=np.zeros(label.shape,dtype=np.complex128)
    for e,(block,key) in enumerate(zip(hb,g[0])):
        n,mm=counts[key[3]],counts[key[4]];padded=np.zeros((2,2,common,common),dtype=np.complex128)
        padded[:,:,:n,:mm]=block.reshape(2,n,2,mm).transpose(0,2,1,3);pred[e]=padded.ravel()
    excluded=shape&~mask;kept=shape&mask
    return {'physical_matrix_elements':int(shape.sum()),'loss_included_elements':int(kept.sum()),'loss_excluded_physical_elements':int(excluded.sum()),'excluded_prediction_max_abs':float(abs(pred[excluded]).max()) if excluded.any() else None,'excluded_prediction_zero_count':int(np.count_nonzero(pred[excluded]==0)),'excluded_dft_max_abs':float(abs(label[excluded]).max()) if excluded.any() else None,'excluded_pred_minus_dft_max_abs':float(abs(pred[excluded]-label[excluded]).max()) if excluded.any() else None,'included_prediction_mae_magnitude':float(np.mean(abs(pred[kept]-label[kept]))),'excluded_prediction_mae_magnitude':float(np.mean(abs(pred[excluded]-label[excluded]))) if excluded.any() else None}

def validation(run):
    p=plan();m=model(run);job=Path(m['jobs']['validation']['directory']);dest=job.parent
    assert not (dest/'summary.json').exists()
    runtime=a.read(job/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    index=a.output_index(job,p['structures']);rows=[];bandrows=[];masks=[];spectra=[];reference=[];quality=[];provenance=[]
    for i,sid in enumerate(p['structures']):
        g=geometry(p['validation_graph'],i);path=index[sid]
        with h5py.File(path) as h:assert h['entries'].dtype==np.dtype('complex128')
        hb=pc.read_hdf5_blocks(path,g[0],g[1]);pred,q=eigens(hb,g,verify=True);dft,qd=eigens(g[4],g,verify=True)
        spectra.append(pred);reference.append(dft);quality.append({'structure':sid,'prediction':q,'dft':qd})
        masks.append({'structure_id':sid,**mask_audit(hb,g)})
        provenance.append({'structure_id':sid,'path':str(path),'sha256':a.file_sha256(path)})
        for sampling,pp,dd in [('Gamma',pred[:1],dft[:1]),('grid4x4',pred,dft)]:
            ps,ds=stats(pp),stats(dd);fermi=(ds['lower']+ds['upper'])/2;near=abs(dd-fermi)<=3;difference=pp-dd;selected=difference[near];assert len(selected)>0
            rows.append({'label':m['label'],'run_id':run,'structure_id':sid,'sampling':sampling,'validation_mae':float(m['formal_row']['validation_mae']),'DFT_gap':ds['gap'],'prediction_gap':ps['gap'],'delta_gap':ps['gap']-ds['gap'],'DFT_E':ds['E'],'prediction_E':ps['E'],'delta_E':ps['E']-ds['E'],'DFT_fermi_gap_midpoint':fermi,'near_fermi_selected_band_k_count':len(selected),'near_fermi_band_count':int(near.any(axis=0).sum()),'near_fermi_max_abs_deviation':float(abs(selected).max()),'near_fermi_RMS_deviation':float(np.sqrt(np.mean(selected**2)))})
            for b in np.flatnonzero(near.any(axis=0)):
                delta=difference[:,b][near[:,b]];bands=dd[:,b][near[:,b]]
                bandrows.append({'label':m['label'],'run_id':run,'structure_id':sid,'sampling':sampling,'validation_mae':float(m['formal_row']['validation_mae']),'band_1based':int(b+1),'selected_k_count':len(delta),'DFT_band_min_selected':float(bands.min()),'DFT_band_max_selected':float(bands.max()),'max_abs_deviation':float(abs(delta).max()),'RMS_deviation':float(np.sqrt(np.mean(delta**2))),'signed_deviation_min':float(delta.min()),'signed_deviation_max':float(delta.max())})
        print(m['label'],'validation',sid,flush=True)
    write(dest/'energy-vs-dft.csv',rows);write(dest/'per-band-near-fermi.csv',bandrows);write(dest/'loss-mask-audit.csv',masks);write(dest/'prediction-provenance.csv',provenance)
    np.savez_compressed(dest/'eigenvalues.npz',prediction=np.array(spectra),dft=np.array(reference),structures=np.array(p['structures']),k_fractional=POINTS)
    save(dest/'summary.json',{'results':rows,'mask_audit':masks,'quality':quality,'runtime':runtime,'fermi_window':'DFT-label fixed-filling 288 gap midpoint +/-3; select by DFT eigenvalue, same sorted band index, no model Fermi alignment','energy_unit':p['energy_unit']})

if __name__=='__main__':
    {'circle':circle,'validation':validation}[sys.argv[1]](sys.argv[2])
