#!/usr/bin/env python3
"""CPU analysis for the isolated N3 follow-up; existing formal scores read-only."""
from __future__ import annotations
import csv,json,sys,tomllib,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import h5py,numpy as np
from evaluation.fp64_noise_validation import ROOT,EXP,SUMMARY,PROTOCOL
from evaluation.smoothness import noise_source as ns
from evaluation.smoothness.score import npy,unpack,partitions,masked
from evaluation.smoothness.metrics import taylor_residual,frobenius
from evaluation.smoothness.noise_baseline import projection,monte_carlo,signed_records
from evaluation.spectral_s2 import output_index
from evaluation.spectral import partition_masks,power_spectrum
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks

def geometry(z,i):return [npy(z,f'{i}:{f}.npy') for f in ('edge_index','edge_attr','edge_key','shape_mask','mask')]
def read_values(path,g,edges):return masked(unpack(path,g[3],g[2]),g[3]&g[4],edges)

def n6_audit(plan):
    a1=ns.read(ns.EXPERIMENT/'manifest.json');rows=[]
    for model in plan['models']:
        material,run=model['material'],model['run_id'];split=ns.read(model['validation_split'])
        tpath=Path(model['checkpoint']['model_path'])/'train.toml';log=tpath.parent.parent/'deepx.log'
        sampler_lines=[s for s in log.read_text().splitlines() if '[dataloader]' in s and any(x in s for x in ('Sampler type','Number of nodes each batch','Number of edges each batch'))]
        for case in a1['settings']:
            if not case['name'].startswith('N6'):continue
            profile=a1['inputs'][material]['profiles'][case['graph']]
            ids=[r['state_id'] for r in profile['records']]
            graph=Path(profile['graph_path']);folder=ns.model_root(material,run)/'settings'/case['name']/'process-00'
            files=output_index(folder,ids)
            with zipfile.ZipFile(graph) as z:
                for i,r in enumerate(profile['records']):
                    actual=str(npy(z,f'{i}:structure_id.npy').item());assert actual==r['state_id']
            rows.append({'material':material,'run_id':run,'setting':case['name'],'input_records':len(ids),'unique_actual_structure_ids':len(set(ids)),
                         'unique_physical_source_ids':len({r['structure_id'] for r in profile['records']}),'outputs':len(files),
                         'output_route':'outputs/<timestamp>/dft/<actual structure_id>/hamiltonian_pred.h5','duplicate_actual_ids':len(ids)-len(set(ids)),
                         'missing_or_extra_outputs':False,'overwriting_explains_N6':False})
        ns.save(Path(model['out'])/'training-validation-evidence.json',{'train_toml':str(tpath),'train_toml_sha256':ns.file_hash(tpath),'log':str(log),'log_sha256':ns.file_hash(log),'dataloader':model['training_dataloader'],'log_lines':sampler_lines,'batch_control_structure_ids':[r['state_id'] for r in model['jobs'][1]['profile']['records']],'validation_membership':all(r['state_id'] in split['validate'] for r in model['jobs'][1]['profile']['records']),
            'limitation':'N6 uses unique actual routing IDs for repeated physical structures. Exact duplicate routing IDs were not used; no claim about untested duplicate-ID overwrite behavior.'})
    ns.csv_write(SUMMARY/'n6-routing-audit.csv',rows)
    return rows

def dtr(model):
    job=model['jobs'][0];out=Path(model['out']);records=job['profile']['records']
    files=output_index(Path(job['directory']),[r['state_id'] for r in records]);m=ns.read(model['formal_manifest'])
    prior=ns.csv_read(ns.SUMMARY/'a0-calibration.csv');prior={(r['structure_id'],r['direction']):r for r in prior if r['material']==model['material'] and r['run_id']==model['run_id']}
    rows=[];noise=[]
    index={r['state_id']:i for i,r in enumerate(records)}
    with zipfile.ZipFile(job['profile']['graph_path']) as z:
        for s in m['structures']:
            sid=str(s['structure_id']);zr=[r for r in records if r['kind']=='zero' and r['source_id']==sid]
            assert len(zr)==10;g=geometry(z,index[zr[0]['state_id']]);pm=partitions(*g[:3])
            center_arrays=[unpack(files[r['state_id']],g[3],g[2]) for r in zr]
            # Retain per-element sigma for all main partitions, and near-target for spectral floor.
            smasks=partition_masks(*g[:3],int(s['target_magnetic_atom']),g[3]&g[4])
            sigma_part={}
            for part,edges in [('full_canonical',pm['full_canonical']),('onsite',pm['onsite']),('hopping',pm['hopping'])]:
                centers=np.stack([masked(v,g[3]&g[4],edges) for v in center_arrays]);stats,std=ns.noise_statistics(centers)
                artifact=out/'elementwise_sigma'/f'{sid}-{part}.npz';artifact.parent.mkdir(exist_ok=True)
                np.savez_compressed(artifact,std=std,mean=np.mean(centers,axis=0),edge_key=g[2][edges],valid_mask=(g[3]&g[4])[edges])
                noise.append({'material':model['material'],'run_id':model['run_id'],'structure_id':sid,'partition':part,**stats,'elementwise_sigma_path':str(artifact)})
                sigma_part[part]=stats['sigma']
            ns.save(out/f'{sid}-spectral-sigma.json',{part:ns.noise_statistics(np.stack([v[mask] for v in center_arrays]))[0] for part,mask in smasks.items()})
            center=masked(center_arrays[0],g[3]&g[4],pm['full_canonical']);stats,_=ns.noise_statistics(np.stack([masked(v,g[3]&g[4],pm['full_canonical']) for v in center_arrays]))
            for direction in ('tangent_1','tangent_2'):
                ordered,steps=signed_records(m,sid,direction)
                samples=np.stack([read_values(files[r['state_id']],g,pm['full_canonical']) for _,r in ordered])
                se,R,S=taylor_residual(center,samples,steps);p,factor,eigen=projection(steps);sigma=stats['sigma'];rn=sigma*np.sqrt(factor)
                mc=monte_carlo(steps,center.size,10000,20261008)*sigma;old=prior[sid,direction]
                rr=R/rn if rn>0 else None
                rows.append({'material':model['material'],'run_id':model['run_id'],'structure_id':sid,'direction':direction,'R_fp64':R,'S_fp64':S,'DTR_fp64':se,'sigma_fp64':sigma,'sigma_method':'ten_repeats_elementwise_sample_variance_ddof1','center_choice':'first_zero_prediction','projection_factor':factor,'signed_steps':json.dumps(steps.tolist()),'R_noise_fp64_RMS':rn,'R_over_R_noise_fp64':rr,'MC_R_mean':float(np.mean(mc)),'MC_R_q025':float(np.quantile(mc,.025)),'MC_R_q50':float(np.quantile(mc,.5)),'MC_R_q975':float(np.quantile(mc,.975)),'MC_repeats':10000,'MC_seed':20261008,'complex_entries':center.size,'historical_R_fp32':float(old['historical_R']),'R_over_R_noise_fp32_proxy':float(old['R_over_R_noise_proxy']),'R_over_R_noise_fp32_N0':float(old['R_over_R_noise_N0']),
                             'diagnostic_label':'undefined_zero_sigma' if rr is None else '<1.5' if rr<1.5 else '1.5-3' if rr<=3 else '>3'})
    ns.csv_write(out/'dtr-points.csv',rows);ns.csv_write(out/'noise.csv',noise)
    assert len(rows)==8
    return rows,noise

def batch(model):
    rows=[];predictions={};labels={};valids={};geoms={}
    job=model['jobs'][1];records=job['profile']['records']
    with zipfile.ZipFile(job['profile']['graph_path']) as z:
        mapping=np.load(__import__('io').BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
        common=int(npy(z,'__info__:common_orbital_num.npy'))
        for i,r in enumerate(records):
            sid=r['state_id'];g=geometry(z,i);counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(z,f'{i}:x.npy')]);geoms[sid]=(g,counts)
            lab=decode_graph_labels(npy(z,f'{i}:label.npy'),g[3],g[2],counts,common)
            masks=decode_graph_labels((g[3]&g[4]).astype(np.complex128),g[3],g[2],counts,common)
            labels[sid]=np.concatenate([v.ravel() for v in lab]);valids[sid]=np.concatenate([v.ravel().real.astype(bool) for v in masks])
    for job in model['jobs'][1:]:
        files=output_index(Path(job['directory']),[r['state_id'] for r in records])
        for r in records:
            sid=r['state_id'];g,counts=geoms[sid];v=np.concatenate([b.ravel() for b in read_hdf5_blocks(files[sid],g[2],counts)]);predictions[job['name'],sid]=v
            delta=(v-labels[sid])[valids[sid]]
            rows.append({'material':model['material'],'run_id':model['run_id'],'structure_id':sid,'batch_size':1 if job['name']=='batch1' else 2,'DFT_MAE_complex_modulus':float(np.mean(abs(delta))),'DFT_MAE_real_imag_average':float(np.mean(abs(delta.real)+abs(delta.imag))/2),'label_valid_entries':len(delta),'raw_path':str(files[sid]),'raw_sha256':ns.file_hash(files[sid])})
    compare=[]
    for r in records:
        sid=r['state_id'];v1=predictions['batch1',sid];v2=predictions['batch2',sid];valid=valids[sid];a,b=[next(row for row in rows if row['structure_id']==sid and row['batch_size']==i) for i in (1,2)]
        alternate=next(x['state_id'] for x in records if x['state_id']!=sid)
        alt=predictions['batch1',alternate]
        cross=float(np.mean(abs(v2-alt))) if v2.shape==alt.shape and np.array_equal(geoms[sid][0][2],geoms[alternate][0][2]) else None
        compare.append({'material':model['material'],'run_id':model['run_id'],'structure_id':sid,'MAE_batch1':a['DFT_MAE_complex_modulus'],'MAE_batch2':b['DFT_MAE_complex_modulus'],'MAE_ratio':b['DFT_MAE_complex_modulus']/a['DFT_MAE_complex_modulus'],'prediction_MAE_batch2_minus_batch1':float(np.mean(abs(v2[valid]-v1[valid]))),'prediction_relative_L2':frobenius(v2[valid]-v1[valid])/frobenius(v1[valid]),'prediction_MAE_to_other_structure_batch1':cross,'simple_two_output_swap_explains_difference':cross is not None and cross<float(np.mean(abs(v2-v1)))})
    ns.csv_write(Path(model['out'])/'batch-mae.csv',rows);ns.csv_write(Path(model['out'])/'batch-comparison.csv',compare)
    return rows,compare

def spectra(model):
    m=model['circle']
    if m is None:return [],[]
    job=model['jobs'][0];out=Path(model['out']);records=job['profile']['records'];circle=[r for r in records if r['kind']=='circle'];assert len(circle)==73
    files=output_index(Path(job['directory']),[r['state_id'] for r in records]);index={r['state_id']:i for i,r in enumerate(records)}
    with zipfile.ZipFile(job['profile']['graph_path']) as z:g=geometry(z,index[circle[0]['state_id']])
    masks=partition_masks(*g[:3],m['target_index'],g[3]&g[4])
    # Memory maps preserve fp64 trajectories without duplicating full matrices in RAM.
    trajectories={};cache=out/'cpu';cache.mkdir(exist_ok=True)
    for part,mask in masks.items():
        trajectories[part]=np.lib.format.open_memmap(cache/f'circle-{part}.npy',mode='w+',dtype=np.complex128,shape=(73,int(mask.sum())))
    for i,r in enumerate(circle):
        v=unpack(files[r['state_id']],g[3],g[2]);assert v.dtype==np.complex128
        for part,mask in masks.items():trajectories[part][i]=v[mask]
    prior=ns.csv_read(ROOT/'results'/model['material']/'spec-rough-v1-s2'/model['run_id']/'spectra.csv')
    sigma=ns.read(out/f'{m["structure_id"]}-spectral-sigma.json')
    rows=[];summaries=[]
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(part,trajectory) in zip(axes.ravel(),trajectories.items()):
        trajectory.flush();s=power_spectrum(trajectory,np.arange(73)*5);P=s['power']
        fp32=sorted([r for r in prior if r['partition']==part],key=lambda r:int(r['abs_k']));p32=np.array([float(r['P_ab']) for r in fp32]);n32=np.mean([[float(r[f'N_{pair}']) for r in fp32] for pair in ['ab','ac','bc']],axis=0)
        n64=np.full(37,2*sigma[part]['sigma']**2/72);n64[[0,36]]/=2
        for k in range(37):rows.append({'material':model['material'],'run_id':model['run_id'],'structure_id':m['structure_id'],'partition':part,'abs_k':k,'P_fp32_S2_ab':float(p32[k]),'N_fp32_mean_three_pairs':float(n32[k]),'P_fp64':float(P[k]),'N_fp64_independent_white_from_zero_sigma':float(n64[k])})
        summary={'material':model['material'],'run_id':model['run_id'],'structure_id':m['structure_id'],'partition':part,'high_band':'20-35 excluding Nyquist','high_power_fp32':float(p32[20:36].sum()),'high_power_fp64':float(P[20:36].sum()),'high_fp64_over_fp32':float(P[20:36].sum()/p32[20:36].sum()),'high_noise_fp32':float(n32[20:36].sum()),'high_noise_fp64_conditional':float(n64[20:36].sum()),'closure_fp64':s['closure_error'],'fp64_log10_power_slope_20_35':float(np.polyfit(np.arange(20,36),np.log10(np.maximum(P[20:36],1e-300)),1)[0]),'fp32_log10_power_slope_20_35':float(np.polyfit(np.arange(20,36),np.log10(p32[20:36]),1)[0]),'fp32_first_order_below_3noise':next((int(k) for k in range(1,36) if p32[k]<3*n32[k]),None),'fp64_first_order_below_3conditional_noise':next((int(k) for k in range(1,36) if P[k]<3*n64[k]),None),'fp64_replicate_circle_count':1}
        summaries.append(summary)
        k=np.arange(1,37);ax.semilogy(k,p32[1:],label='S2 fp32 P (a,b mean)',color='tab:blue');ax.semilogy(k,P[1:],label='N3 fp64 P (one circle)',color='tab:orange');ax.semilogy(k,n32[1:],':',label='S2 fp32 repeat noise',color='tab:blue');ax.semilogy(k,n64[1:],':',label='fp64 zero white-noise reference',color='tab:orange');ax.set_title(part);ax.set_xlabel('|k|');ax.set_ylabel('P(|k|)');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle(f'{model["material"]} / {model["run_id"]} / {m["structure_id"]} — first great circle');fig.tight_layout();fig.savefig(out/'fp32-fp64-spectra.png',dpi=180);fig.savefig(out/'fp32-fp64-spectra.svg');plt.close(fig)
    ns.csv_write(out/'spectra.csv',rows);ns.csv_write(out/'spectral-comparison.csv',summaries)
    return rows,summaries

def analyze():
    plan=ns.read(EXP/'manifest.json');SUMMARY.mkdir(exist_ok=True,parents=True)
    points=[];noise=[];mae=[];batchcomp=[];spectralrows=[];spectralcomp=[];models=[]
    for model in plan['models']:
        for job in model['jobs']:
            status=Path(job['directory'])/'status.json'
            if not status.exists() or ns.read(status)['status']!='done':raise RuntimeError(f'Not complete: {model["run_id"]}/{job["name"]}')
        out=Path(model['out'])
        if (out/'dtr-points.csv').exists() and (out/'noise.csv').exists():
            a=ns.csv_read(out/'dtr-points.csv');b=ns.csv_read(out/'noise.csv')
            categorical={'material','run_id','structure_id','direction','sigma_method','center_choice','signed_steps','diagnostic_label'}
            for row in a:
                for key in row.keys()-categorical:
                    row[key]=(int(row[key]) if key in {'MC_repeats','MC_seed','complex_entries'} else float(row[key])) if row[key] else None
        else:a,b=dtr(model)
        points+=a;noise+=b
        c,d=batch(model);mae+=c;batchcomp+=d
        if model['circle'] is not None and (out/'spectra.csv').exists() and (out/'spectral-comparison.csv').exists():
            e,f=ns.csv_read(out/'spectra.csv'),ns.csv_read(out/'spectral-comparison.csv')
        else:e,f=spectra(model)
        spectralrows+=e;spectralcomp+=f
        ratios=[r['R_over_R_noise_fp64'] for r in a if r['R_over_R_noise_fp64'] is not None]
        models.append({'material':model['material'],'run_id':model['run_id'],'points':len(a),'R_fp64_median':float(np.median([r['R_fp64'] for r in a])),'sigma_fp64_min':min(r['sigma_fp64'] for r in a),'sigma_fp64_max':max(r['sigma_fp64'] for r in a),'R_over_R_noise_fp64_median':float(np.median(ratios)) if ratios else None,'fp64_lt1p5':sum(r<1.5 for r in ratios),'fp64_1p5to3':sum(1.5<=r<=3 for r in ratios),'fp64_gt3':sum(r>3 for r in ratios),'undefined_zero_sigma':8-len(ratios),'fp32_proxy_median':float(np.median([r['R_over_R_noise_fp32_proxy'] for r in a])),'fp32_N0_median':float(np.median([r['R_over_R_noise_fp32_N0'] for r in a])),'batch_MAE_ratio_min':min(r['MAE_ratio'] for r in d),'batch_MAE_ratio_max':max(r['MAE_ratio'] for r in d),'training_validation_batch_size':model['training_dataloader']['batch_size'],'training_validation_sampler':model['training_dataloader']['sampler_type']})
        print('analyzed',model['run_id'],flush=True)
    n6=n6_audit(plan)
    for name,rows in [('dtr-points.csv',points),('noise.csv',noise),('batch-mae.csv',mae),('batch-comparison.csv',batchcomp),('spectra.csv',spectralrows),('spectral-comparison.csv',spectralcomp),('models.csv',models)]:ns.csv_write(SUMMARY/name,rows)
    assert len(points)==40 and len({(r['material'],r['run_id'],r['structure_id'],r['direction']) for r in points})==40
    assert len(models)==5 and len(mae)==20 and len(spectralrows)==3*4*37
    for path,sha in plan['source_sha256'].items():
        if ns.file_hash(path)!=sha:raise RuntimeError(f'Retained source changed: {path}')
    ns.save(SUMMARY/'acceptance.json',{'status':'passed','models':5,'unique_directions':40,'circle_targets':3,'circle_predictions':219,'batch_predictions':20,'center_repeats':200,'dtr_perturbation_predictions':240,'raw_predictions':679,'N6_audit_settings':len(n6),'source_hashes_verified':len(plan['source_sha256']),'finished':ns.stamp()})

if __name__=='__main__':analyze()
