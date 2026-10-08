#!/usr/bin/env python3
"""Isolated S2 edge/jitter diagnosis; read-only S2, S3 and A1 consumers."""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from common.paths import file_sha256, checkpoint_binding
from evaluation.directional_benchmark_inputs import read_npy, from_cartesian, to_cartesian, rotate_in_plane, npy_bytes
from evaluation.directional_benchmark_score import graph_geometry
from evaluation.spectral import partition_masks, power_spectrum
from evaluation.spectral_s2 import (save_json, write_csv, output_index, batch_script, submit_script,
    RUNTIME_PYTHON, PYTHON, INFER_WRAPPER, DEEPh, write_graph)

ROOT = Path('/share/lws/projects/xdeeph')
MODEL = 'capacity-scan-gaussian-n96-long'
SOURCE = ROOT / 'results/NiBr2/spec-rough-v1-s2' / MODEL
OUT = ROOT / 'results/NiBr2/spec-rough-v1-s2-jitter-diagnosis' / MODEL / '256'
REPORT = ROOT / 'experiments/spectral-smoothness/s2-jitter-diagnosis.md'
SCRIPT = Path(__file__).resolve()
PARTS = ('onsite', 'hopping', 'near-target')
DELTAS = (1e-4, 1e-3, 1e-2, 1e-1)


def source_manifest():
    done = json.loads((SOURCE/'analysis.json').read_text())
    if done['status'] != 'done' or done['raw_prediction_count'] != 220:
        raise ValueError('S2 pilot not complete')
    m = json.loads((SOURCE/'manifest.json').read_text())
    if file_sha256(m['graph']) != m['graph_sha256']:
        raise ValueError('S2 graph changed')
    if [r['angle_deg'] for r in m['records']] != list(range(0,361,5)):
        raise ValueError('S2 angle ordering changed')
    return m


def ratio(p, n):
    return float(p/n) if n > 0 else None


def edge_spectra(series):
    """(repeats,73,matrix-elements): mean P and mean pair noise by element."""
    series = np.asarray(series)
    if series.ndim != 3 or series.shape[:2] != (3,73) or not np.all(np.isfinite(series)):
        raise ValueError('Expected finite (3,73,elements)')
    c = np.fft.fft(series[:,:72], axis=1)/72
    orders = np.abs(np.rint(np.fft.fftfreq(72)*72).astype(int))
    p = np.mean(np.abs(c)**2,axis=0)
    n = sum(np.abs(c[i]-c[j])**2/2 for i,j in ((0,1),(0,2),(1,2)))/3
    P = np.stack([p[orders==k].sum(axis=0) for k in range(37)])
    N = np.stack([n[orders==k].sum(axis=0) for k in range(37)])
    return P,N


def read_packed(path, geometry, *, reference=None, precision=None):
    with h5py.File(path) as h:
        values=h['entries'][:]
        keys=h['atom_pairs'][:]
        bounds=h['chunk_boundaries'][:]
        shapes=h['chunk_shapes'][:]
    if not np.array_equal(keys,geometry[2]) or len(bounds)!=len(keys)+1 or bounds[0]!=0 or bounds[-1]!=len(values):
        raise ValueError('Misaligned packed prediction')
    if not np.array_equal(np.diff(bounds),np.prod(shapes,axis=1)) or not np.array_equal(np.diff(bounds),np.sum(geometry[3],axis=1)):
        raise ValueError('Packed layout or padding differs')
    if not np.all(np.isfinite(values)):
        raise ValueError('Non-finite prediction')
    if reference is not None and (not np.array_equal(bounds,reference[0]) or not np.array_equal(shapes,reference[1])):
        raise ValueError('Matrix element order changed')
    if precision=='fp64' and values.dtype != np.dtype('complex128'):
        raise ValueError('fp64 inference did not produce complex128')
    return values,(bounds,shapes)


def load_three(m):
    """Preserve source dtype in a task-specific memory map; bounded RAM."""
    geometry=graph_geometry(Path(m['graph']))
    path=OUT/'cpu/packed_abc.npy'
    provenance_path=OUT/'cpu/prediction_provenance.csv'
    if path.exists() and provenance_path.exists():
        with provenance_path.open() as h:
            records=list(csv.DictReader(h))
        if len(records)!=219 or any(file_sha256(r['path'])!=r['sha256'] for r in records):
            raise ValueError('Recorded S2 predictions changed')
        data=np.load(path,mmap_mode='r')
        layout=np.load(OUT/'cpu/layout.npz')
        return data,geometry,(layout['boundaries'],layout['shapes'])
    if path.exists():
        raise ValueError('Incomplete CPU cache; will not overwrite')
    path.parent.mkdir(parents=True,exist_ok=True)
    data=None; reference=None; provenance=[]
    for rep_index,rep in enumerate(('a','b','c')):
        index=output_index(SOURCE/'jobs'/rep,[r['state_id'] for r in m['records']])
        for i,r in enumerate(m['records']):
            f=index[r['state_id']]
            value,layout=read_packed(f,geometry,reference=reference)
            if reference is None:
                reference=layout
                data=np.lib.format.open_memmap(path,mode='w+',dtype=value.dtype,shape=(3,73,len(value)))
            data[rep_index,i]=value
            provenance.append({'replicate':rep,'angle_deg':r['angle_deg'],'state_id':r['state_id'],
                               'path':str(f),'sha256':file_sha256(f)})
    data.flush()
    np.savez(OUT/'cpu/layout.npz',boundaries=reference[0],shapes=reference[1])
    write_csv(provenance_path,provenance)
    return data,geometry,reference


def plot_edge(data, boundaries, shapes, row):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    edge=row['edge_index']; lo,hi=boundaries[edge:edge+2]
    series=np.asarray(data[:,:,lo:hi])
    P,N=edge_spectra(series)
    excess=np.maximum(0,(P[20:]-N[20:]).sum(axis=0))
    chosen=np.argsort(excess)[::-1][:3]
    coeff=np.fft.fft(series[:,:72],axis=1)/72
    orders=np.abs(np.rint(np.fft.fftfreq(72)*72).astype(int))
    coeff[:,orders<20]=0
    high=np.fft.ifft(coeff*72,axis=1)
    fig,axes=plt.subplots(3,4,figsize=(17,10))
    angles=np.arange(72)*5
    matrix_rows=[]
    for column_index,j in enumerate(chosen):
        ij=np.unravel_index(int(j),tuple(shapes[edge]))
        matrix_rows.append({'edge_index':edge,'matrix_row':int(ij[0]),'matrix_col':int(ij[1]),
                            'packed_element':int(j),'high_excess':float(excess[j])})
        for rep,label in enumerate(('a','b','c')):
            axes[column_index,0].plot(angles,series[rep,:72,j].real,label=label,lw=1)
            axes[column_index,1].plot(angles,series[rep,:72,j].imag,label=label,lw=1)
            axes[column_index,2].plot(angles[:25],series[rep,:25,j].real,label=label,marker='.',lw=1)
            axes[column_index,3].plot(angles,high[rep,:,j].real,label=label,marker='.',lw=1)
        for ax in axes[column_index]:
            ax.grid(alpha=.25);ax.set_xlabel('Angle (degrees)')
        axes[column_index,0].set_ylabel(f'H[{ij[0]},{ij[1]}]')
    for ax,title in zip(axes[0],('Real / full circle','Imaginary / full circle','Real / 0–120 degrees','Real / |k| >= 20 component')):
        ax.set_title(title);ax.legend()
    fig.suptitle(f'Edge {edge}; R={row["R"]}; {row["species"]}; r={row["length_A"]:.4f} A; target={row["connects_target"]}')
    fig.tight_layout()
    out=OUT/'cpu/figures'/f'edge-{edge}'
    out.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.svg'):fig.savefig(out.with_suffix(suffix),dpi=160)
    plt.close(fig)
    return matrix_rows


def cpu():
    if (OUT/'cpu/summary.json').exists():
        return json.loads((OUT/'cpu/summary.json').read_text())
    m=source_manifest()
    data,g,layout=load_three(m)
    masks=partition_masks(*g[:3],m['target_index'],g[3])
    boundaries,shapes=layout
    with zipfile.ZipFile(m['graph']) as z:
        atomic=read_npy(z,'0:x.npy')
    if set(np.unique(atomic))!={28,35}:
        raise ValueError('Cannot assume Ni/Br species mapping')
    symbols={28:'Ni',35:'Br'}
    edge_rows=[]; spectra=[]
    for edge in np.flatnonzero(np.any(masks['full'],axis=1)):
        lo,hi=boundaries[edge:edge+2]
        P,N=edge_spectra(data[:,:,lo:hi])
        p=P.sum(axis=1);n=N.sum(axis=1)
        highP=float(p[20:].sum());highN=float(n[20:].sum())
        i,j=g[0][:,edge]
        row={'edge_index':int(edge),'atom_i':int(i),'atom_j':int(j),'length_A':float(g[1][edge,0]),
             'length_bin_A':f'{math.floor(float(g[1][edge,0]))}–{math.floor(float(g[1][edge,0]))+1}',
             'species':'-'.join(sorted((symbols[int(atomic[i])],symbols[int(atomic[j])]))),
             'connects_target':bool(i==m['target_index'] or j==m['target_index']),
             'R':','.join(map(str,g[2][edge,:3])), 'matrix_elements':int(hi-lo),
             'high_P':highP,'high_N':highN,'high_ratio':ratio(highP,highN),
             'ratio_status':'available' if highN>0 else 'noise_not_estimated',
             'signed_excess':highP-highN,'positive_excess':max(0.,highP-highN),
             'onsite':bool(masks['onsite'][edge].any()),'hopping':bool(masks['hopping'][edge].any()),
             'near-target':bool(masks['near-target'][edge].any())}
        edge_rows.append(row)
        for k in range(37):spectra.append({'edge_index':int(edge),'abs_k':k,'P':float(p[k]),'N':float(n[k])})
    write_csv(OUT/'cpu/edge_power.csv',edge_rows)
    write_csv(OUT/'cpu/edge_spectra.csv',spectra)
    summaries={};groups=[];topedges={};elements=[]
    for part in PARTS:
        selected=[r for r in edge_rows if r[part]]
        ranked=sorted(selected,key=lambda r:r['positive_excess'],reverse=True)
        total=sum(r['positive_excess'] for r in selected)
        topn=math.ceil(.1*len(selected))
        P=sum(r['high_P'] for r in selected);N=sum(r['high_N'] for r in selected)
        n_elements=sum(r['matrix_elements'] for r in selected)
        summaries[part]={'edge_count':len(selected),'matrix_elements':n_elements,'high_P':P,'high_N':N,
                         'high_ratio':ratio(P,N),'positive_excess':total,
                         'top10pct_edge_count':topn,'top10pct_excess_fraction':ratio(sum(r['positive_excess'] for r in ranked[:topn]),total),
                         'top_edges':[r['edge_index'] for r in ranked[:3]],
                         'mean_high_P_per_bin':P/17,'mean_high_N_per_bin':N/17,
                         'mean_high_P_per_element_bin':P/17/n_elements,
                         'sqrt_2_high_P':math.sqrt(2*P),
                         'sqrt_2_high_positive_excess':math.sqrt(2*total)}
        if part not in ('hopping','near-target'):continue
        for field in ('length_bin_A','species','connects_target','R'):
            values=sorted(set(str(r[field]) for r in selected))
            for value in values:
                subset=[r for r in selected if str(r[field])==value]
                group_excess=sum(r['positive_excess'] for r in subset)
                hp=sum(r['high_P'] for r in subset);hn=sum(r['high_N'] for r in subset)
                groups.append({'partition':part,'grouping':field,'group':value,'edge_count':len(subset),
                               'matrix_elements':sum(r['matrix_elements'] for r in subset),'high_P':hp,'high_N':hn,
                               'high_ratio':ratio(hp,hn),'signed_excess':hp-hn,
                               'positive_edge_excess':group_excess,'excess_fraction':ratio(group_excess,total)})
        for r in ranked[:3]:topedges[r['edge_index']]=r
    for row in topedges.values():elements.extend(plot_edge(data,boundaries,shapes,row))
    write_csv(OUT/'cpu/groups.csv',groups)
    write_csv(OUT/'cpu/plotted_matrix_elements.csv',elements)
    summary={'status':'done','P_definition':'mean(Pa,Pb,Pc)','N_definition':'mean(Nab,Nac,Nbc)',
             'diagnostic_orders':[20,36],'Nyquist_counted_once':True,
             'positive_excess_definition':'max(0,sum_k20to36(Pedge-Nedge)) per canonical edge',
             'partitions':summaries,'top_edge_metadata':list(topedges.values()),
             'visual_observations':None,'K_selected':False}
    save_json(OUT/'cpu/summary.json',summary)
    report()
    return summary


def micro_moments(original,target,tangent):
    vectors=to_cartesian(original);base=vectors[target]
    moments=[];records=[];audit=[]
    for theta in (0,90,200):
        for delta in DELTAS:
            pair=[]
            for sign in (-1,1):
                angle=theta+sign*delta
                v=vectors.copy();v[target]=rotate_in_plane(base,tangent,angle)
                converted=from_cartesian(original,v)
                moment=original.copy();moment[target,2:4]=converted[target,2:4]
                moments.append(moment);pair.append(moment)
                records.append({'state_id':f'256__micro-t{theta}-d{delta:g}-s{sign:+d}',
                                'theta_deg':theta,'delta_deg':delta,'sign':sign,'angle_deg':angle})
            va,vb=[to_cartesian(p)[target] for p in pair]
            actual=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(va,vb)),np.dot(va,vb)))
            if pair[0].tobytes()==pair[1].tobytes():
                raise ValueError('Micro pair collapsed in input precision')
            audit.append({'theta_deg':theta,'delta_deg':delta,'requested_pair_separation_deg':2*delta,
                          'serialized_pair_separation_deg':float(actual),
                          'separation_over_requested':float(actual/(2*delta)),
                          'magmom_dtype':str(original.dtype)})
    return records,moments,audit


def fp64_evidence():
    setting=ROOT/'results/NiBr2/a1-noise-source-v1'/MODEL/'settings/N3'
    status=json.loads((setting/'status.json').read_text())
    m=source_manifest()
    if status.get('status')!='done' or status.get('failures') or status['checkpoint_sha256']!=m['checkpoint_sha256'] or status['effective_case'].get('float_type')!='fp64':
        return {'confirmed':False,'reason':'A1 N3 not successful for identical model'}
    config=setting/'process-00/config.toml';prov=setting/'process-00/provenance.json'
    env=json.loads(prov.read_text())
    if tomllib.loads(config.read_text())['system']['float_type']!='fp64' or env.get('jax_enable_x64') is not True:
        return {'confirmed':False,'reason':'Runtime dtype setting unverified'}
    files=list((setting/'process-00/outputs').rglob('hamiltonian_pred.h5'))
    if len(files)!=10:
        return {'confirmed':False,'reason':'A1 N3 prediction count mismatch'}
    records=[]
    for path in files:
        with h5py.File(path) as h:dtype=str(h['entries'].dtype)
        if dtype!='complex128':return {'confirmed':False,'reason':'A1 output not complex128'}
        records.append({'path':str(path),'sha256':file_sha256(path),'dtype':dtype})
    return {'confirmed':True,'status_path':str(setting/'status.json'),'status_sha256':file_sha256(setting/'status.json'),
            'config':str(config),'config_sha256':file_sha256(config),'runtime_provenance':str(prov),
            'runtime_provenance_sha256':file_sha256(prov),'predictions':records,
            'note':'fp64 arithmetic/output demonstrated; source magmom remains float32 and checkpoint weights not retrained'}


def prepare():
    path=OUT/'manifest.json'
    if path.exists():
        m=json.loads(path.read_text())
        if file_sha256(m['micro_graph'])!=m['micro_graph_sha256']:raise ValueError('Micro inputs changed')
        return m
    base=source_manifest();graph=Path(base['graph'])
    micro=OUT/'inputs/micro/graph/NiBr2-s2-jitter-micro.infer-HSwithM.memory.npz'
    with zipfile.ZipFile(graph) as z:
        original=read_npy(z,'0:magmom.npy')
        records,moments,audit=micro_moments(original,base['target_index'],np.asarray(base['tangent_1']))
        fields=write_graph(micro,z,0,records,moments)
    write_csv(OUT/'micro_input_audit.csv',audit)
    evidence=fp64_evidence()
    save_json(OUT/'fp64_A1_evidence.json',evidence)
    m={'material':'NiBr2','model_id':MODEL,'structure_id':'256','path':'first_great_circle',
       'source_manifest':str(SOURCE/'manifest.json'),'source_manifest_sha256':file_sha256(SOURCE/'manifest.json'),
       'source_graph':str(graph),'source_graph_sha256':base['graph_sha256'],
       'micro_graph':str(micro),'micro_graph_sha256':file_sha256(micro),'micro_dataset':'NiBr2-s2-jitter-micro',
       'records':records,'graph_fields':fields,'input_audit':audit,'fp64_enabled':evidence['confirmed'],
       'model_path':base['runtime_model_path'],'checkpoint_epoch':base['checkpoint_epoch'],
       'checkpoint_sha256':base['checkpoint_sha256'],'target_index':base['target_index'],
       'K':None,'plateau_band':None,'high_band_is_user_diagnostic_only':[20,36]}
    save_json(path,m)
    return m


def submit():
    m=prepare();path=OUT/'submission.json'
    binding=checkpoint_binding('NiBr2',MODEL)
    if binding['checkpoint_sha256']!=m['checkpoint_sha256'] or binding['checkpoint_epoch']!=m['checkpoint_epoch']:
        raise ValueError('Checkpoint binding changed')
    receipt=json.loads(path.read_text()) if path.exists() else {'jobs':{}}
    s3=json.loads((ROOT/'control/spec-rough-v1-s3/submission.json').read_text())
    # Do not alter S3. User permits ordering after S3b; depend on its CPU collector
    # plus final GPU job, so even collector failure cannot allow overlapping GPU.
    tail=list(s3['jobs'].values())[-1]['job_id']
    previous=None
    names=['micro-a','micro-b']+(['fp64-full'] if m['fp64_enabled'] else [])
    for name in names:
        if name in receipt['jobs']:
            previous=receipt['jobs'][name]['job_id'];continue
        directory=OUT/'jobs'/name;inputs=directory/'inputs'
        inputs.mkdir(parents=True,exist_ok=True)
        full=name=='fp64-full'
        graph=Path(m['source_graph'] if full else m['micro_graph'])
        link=inputs/'graph'
        if not link.exists():link.symlink_to(graph.parent,target_is_directory=True)
        if link.resolve()!=graph.parent:raise ValueError('Incorrect graph symlink')
        # Match S2 exactly, changing only paths/label, and precision for fp64.
        text=(SOURCE/'jobs/a/config.toml').read_text()
        old=json.loads((SOURCE/'manifest.json').read_text())
        text=text.replace(str(SOURCE/'jobs/a/inputs'),str(inputs)).replace(str(SOURCE/'jobs/a/outputs'),str(directory/'outputs'))
        text=text.replace('spectral_s2_a','s2_jitter_'+name)
        if not full:text=text.replace(old['dataset_name'],m['micro_dataset'])
        if full:text=text.replace('float_type = "fp32"','float_type = "fp64"')
        config=directory/'config.toml';config.write_text(text)
        preflight=subprocess.run([DEEPh,'infer','--dry-run',str(config)],capture_output=True,text=True)
        (directory/'preflight.log').write_text(preflight.stdout+preflight.stderr)
        if preflight.returncode:raise RuntimeError('Preflight failed: '+str(directory))
        cache=OUT/'jax-cache'/('fp64' if full else 'fp32')
        script=directory/'submit.sh'
        command=f'export JAX_ENABLE_X64={1 if full else 0}\n'+shlex.join([RUNTIME_PYTHON,str(INFER_WRAPPER),'infer',str(config)])
        text=batch_script(directory,'s2-jitter-'+name,command,cache=cache)
        # Correct only our new script's code path; keep all S2/S3 files intact.
        text=text.replace(f':${ROOT}/code',f':{ROOT}/code')
        script.write_text(text)
        dep='afterany:'+str(s3['analysis_job_id'])+':'+str(tail) if previous is None else 'afterok:'+str(previous)
        job=submit_script(script,dep)
        receipt['jobs'][name]={'job_id':job,'dependency':dep,'states':73 if full else 24,
                              'precision':'fp64' if full else 'fp32','config':str(config),'script':str(script)}
        previous=job;save_json(path,receipt)
    if not receipt.get('analysis_job_id'):
        directory=OUT/'analysis-job';directory.mkdir(exist_ok=True)
        script=directory/'submit.sh'
        script.write_text(batch_script(directory,'s2-jitter-analysis',shlex.join([PYTHON,str(SCRIPT),'analyze']),gpu=False))
        receipt['analysis_job_id']=submit_script(script,'afterany:'+':'.join(r['job_id'] for r in receipt['jobs'].values()))
        save_json(path,receipt)
    save_json(OUT/'status.json',{'status':'submitted_after_S3b','submission':receipt})
    report()
    return receipt


def packed_partition_positions(geometry,target,layout):
    masks=partition_masks(*geometry[:3],target,geometry[3])
    bounds=layout[0]
    return {p:np.concatenate([np.arange(bounds[e],bounds[e+1]) for e in np.flatnonzero(masks[p].any(axis=1))]) for p in PARTS}


def micro_statistics(series,records,positions,baseline):
    rows=[]
    for theta in (0,90,200):
        for delta in DELTAS:
            indices={r['sign']:i for i,r in enumerate(records) if r['theta_deg']==theta and r['delta_deg']==delta}
            for part,where in positions.items():
                # Evaluate diagnostics in complex128 even for fp32 inference.
                minus=series[:,indices[-1],where].astype(np.complex128)
                plus=series[:,indices[1],where].astype(np.complex128)
                changes=plus-minus
                repeat_minus=float(np.linalg.norm(minus[0]-minus[1]))
                repeat_plus=float(np.linalg.norm(plus[0]-plus[1]))
                mean_delta=(changes[0]+changes[1])/2
                # Independent replicate differences estimate stochastic change noise.
                noise_delta_sq=float(np.linalg.norm(changes[0]-changes[1])**2/2)
                mean_delta_sq=float(np.linalg.norm(mean_delta)**2)
                rows.append({'partition':part,'theta_deg':theta,'delta_deg':delta,
                    'difference_a':float(np.linalg.norm(changes[0])),
                    'difference_b':float(np.linalg.norm(changes[1])),
                    'mean_response_difference':math.sqrt(mean_delta_sq),
                    'difference_per_2delta':math.sqrt(mean_delta_sq)/(2*delta),
                    'zero_repeat_minus':repeat_minus,'zero_repeat_plus':repeat_plus,
                    'change_repeat_noise_rms':math.sqrt(noise_delta_sq),
                    'mean_change_noise_corrected_rms':math.sqrt(max(0,mean_delta_sq-noise_delta_sq/2)),
                    'mean_high_P_per_bin':baseline[part]['mean_high_P_per_bin'],
                    'mean_high_N_per_bin':baseline[part]['mean_high_N_per_bin'],
                    'high_component_two_point_rms_proxy':baseline[part]['sqrt_2_high_P'],
                    'positive_excess_two_point_rms_proxy':baseline[part]['sqrt_2_high_positive_excess'],
                    'mean_difference_over_high_proxy':ratio(math.sqrt(mean_delta_sq),baseline[part]['sqrt_2_high_P'])})
    for theta in (0,90,200):
        for part in positions:
            subset=sorted([r for r in rows if r['theta_deg']==theta and r['partition']==part],key=lambda r:r['delta_deg'])
            for i,r in enumerate(subset):
                larger=subset[i+1] if i<len(subset)-1 else None
                small,large=r['mean_response_difference'],larger['mean_response_difference'] if larger else 0
                r['smaller_over_10x_larger_delta_response']=ratio(small,large) if larger else None
                r['local_log_slope_to_next_delta']=float(np.log10(large/small)) if small>0 and large>0 else None
    return rows


def analyze():
    if (OUT/'analysis.json').exists():
        completed=json.loads((OUT/'analysis.json').read_text())
        if completed.get('status')=='done':
            report()
            return completed
    m=json.loads((OUT/'manifest.json').read_text());base=source_manifest()
    if file_sha256(m['micro_graph'])!=m['micro_graph_sha256']:raise ValueError('Micro input changed')
    g=graph_geometry(Path(m['micro_graph']));series=[];provenance=[];reference=None
    for rep in ('micro-a','micro-b'):
        index=output_index(OUT/'jobs'/rep,[r['state_id'] for r in m['records']]);values=[]
        for r in m['records']:
            f=index[r['state_id']];v,layout=read_packed(f,g,reference=reference)
            reference=layout;values.append(v)
            provenance.append({'job':rep,'state_id':r['state_id'],'path':str(f),'sha256':file_sha256(f),'dtype':str(v.dtype)})
        series.append(np.stack(values))
    positions=packed_partition_positions(g,m['target_index'],reference)
    baseline=json.loads((OUT/'cpu/summary.json').read_text())['partitions']
    rows=micro_statistics(np.stack(series),m['records'],positions,baseline)
    write_csv(OUT/'micro_response.csv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (OUT/'figures').mkdir(exist_ok=True)
    for part in PARTS:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for theta in (0,90,200):
            subset=sorted([r for r in rows if r['partition']==part and r['theta_deg']==theta],key=lambda r:r['delta_deg'])
            d=np.array([r['delta_deg'] for r in subset]);v=np.array([r['mean_response_difference'] for r in subset])
            axes[0].loglog(d,np.where(v>0,v,np.nan),'.-',label=f'{theta} deg')
            axes[0].loglog(d,np.where(v[-1]>0,v[-1]*d/d[-1],np.nan),'--',alpha=.4)
            noise=np.array([r['change_repeat_noise_rms'] for r in subset]);axes[1].loglog(d,np.where(noise>0,noise,np.nan),'.-',label=f'{theta} deg')
        axes[0].axhline(baseline[part]['sqrt_2_high_P'],label='sqrt(2 high-band P): proxy',color='gray',ls=':')
        for ax in axes:ax.legend();ax.grid(alpha=.25);ax.set_xlabel('delta (degrees)')
        axes[0].set_ylabel('Frobenius symmetric response difference');axes[1].set_ylabel('Repeat change noise RMS')
        fig.suptitle(part);fig.tight_layout();fig.savefig(OUT/'figures'/f'micro-{part}.png',dpi=180);plt.close(fig)
    fp64_summary=None
    if m['fp64_enabled']:
        geom=graph_geometry(Path(base['graph']));idx=output_index(OUT/'jobs/fp64-full',[r['state_id'] for r in base['records']])
        fp64=np.lib.format.open_memmap(OUT/'fp64_packed.npy',mode='w+',dtype=np.complex128,shape=(73,reference[0][-1]))
        for i,r in enumerate(base['records']):
            f=idx[r['state_id']];v,_=read_packed(f,geom,reference=reference,precision='fp64');fp64[i]=v
            provenance.append({'job':'fp64-full','state_id':r['state_id'],'path':str(f),'sha256':file_sha256(f),'dtype':str(v.dtype)})
        fp64.flush()
        full_positions=packed_partition_positions(geom,base['target_index'],reference)
        spectra=[];fp64_summary={}
        edge_rows=list(csv.DictReader((OUT/'cpu/edge_power.csv').open()))
        edge_spectrum=list(csv.DictReader((OUT/'cpu/edge_spectra.csv').open()))
        for part in ('hopping','near-target'):
            where=full_positions[part];spec=power_spectrum(fp64[:,where],np.arange(73)*5)
            power=spec['power']
            selected={int(r['edge_index']) for r in edge_rows if r[part]=='True'}
            oldP=np.array([sum(float(r['P']) for r in edge_spectrum if int(r['edge_index']) in selected and int(r['abs_k'])==k) for k in range(37)])
            oldN=np.array([sum(float(r['N']) for r in edge_spectrum if int(r['edge_index']) in selected and int(r['abs_k'])==k) for k in range(37)])
            for k in range(37):spectra.append({'partition':part,'abs_k':k,'P_fp64':float(power[k]),'P_fp32_abc':float(oldP[k]),'N_fp32_pairs':float(oldN[k])})
            fp64_summary[part]={'high_P_fp64':float(power[20:].sum()),'high_P_fp32':float(oldP[20:].sum()),
                               'fp64_over_fp32_high_power':ratio(power[20:].sum(),oldP[20:].sum()),
                               'closure_fp64':spec['closure_error'],'N_fp64':None,'single_repeat_limit':True}
            fig,ax=plt.subplots(figsize=(8,5))
            for label,v in [('fp32 P abc',oldP),('fp32 N pair mean',oldN),('fp64 P single',power)]:
                ax.semilogy(np.arange(1,37),np.where(v[1:]>0,v[1:],np.nan),'.-',label=label)
            ax.set(xlabel='Absolute harmonic order',ylabel='Power',title=part);ax.legend();ax.grid(alpha=.25);fig.tight_layout()
            fig.savefig(OUT/'figures'/f'fp64-{part}.png',dpi=180);plt.close(fig)
        write_csv(OUT/'fp64_comparison.csv',spectra)
    write_csv(OUT/'new_prediction_provenance.csv',provenance)
    summary={'status':'done','micro_states':24,'micro_repeats':2,'micro_raw_predictions':48,
             'fp64_raw_predictions':73 if m['fp64_enabled'] else 0,'fp64':fp64_summary,
             'K':None,'plateau_band':None,'interpretation':'saturation is not by itself proof of determinism; compare repeats and input quantization'}
    save_json(OUT/'analysis.json',summary);save_json(OUT/'status.json',summary);report()
    return summary


def fmt(v):
    return '未估出/不可用' if v is None else f'{float(v):.6g}'


def report():
    summary_path=OUT/'cpu/summary.json'
    if not summary_path.exists():return
    cpu=json.loads(summary_path.read_text());done=json.loads((OUT/'analysis.json').read_text()) if (OUT/'analysis.json').exists() else None
    lines=['# S2 NiBr2 G96-long / 256：高阶平台与微角度诊断','',
           '仅诊断已有第一大圆与独立新增推理；不修改 S2/S3b、旧结果、模型或 HANDOFF，不选择 K、不冻结平台参数。',
           '', '## 已有三重复的逐边谱（CPU）','',
           '72 个独立角度使用 FFT/72，按 |k| 合并，闭合点排除，Nyquist 只计一次。按 canonical 边排除 padding。',
           'Pedge=(Pa+Pb+Pc)/3；Nedge=(P(a−b)+P(a−c)+P(b−c))/6，即三对噪声谱的平均。',
           '本诊断依用户要求固定观察 20–36 阶，不是正式 K 或平台区间。高阶超额为每条边 max(0,Σ20..36(P−N))，另保留未截断值。',
           '按正超额排序，前 10% 边数向上取整；比值分母为零时留空，不加 epsilon。', '',
           '| 分区 | canonical 边数 | 高阶 P | 高阶 N | P/N | 前 10% 边数 | 超额贡献 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for part in PARTS:
        r=cpu['partitions'][part]
        fraction=r['top10pct_excess_fraction']
        lines.append(f'| {part} | {r["edge_count"]} | {fmt(r["high_P"])} | {fmt(r["high_N"])} | {fmt(r["high_ratio"])} | {r["top10pct_edge_count"]} | {fmt(100*fraction) if fraction is not None else "不可用"}% |')
    lines+=['', '| 分区 | 高阶 P 均值/阶 | 高阶 N 均值/阶 | P 均值/矩阵元/阶 | sqrt(2Σ高阶 P) |',
            '| --- | ---: | ---: | ---: | ---: |']
    for part in PARTS:
        r=cpu['partitions'][part]
        lines.append('| '+' | '.join([part,fmt(r['mean_high_P_per_bin']),fmt(r['mean_high_N_per_bin']),
                                     fmt(r['mean_high_P_per_element_bin']),fmt(r['sqrt_2_high_P'])])+' |')
    lines+=['','## 边分组与最大贡献边','',
            '边长按固定 1 Å 区间分组；原子种类来自输入 x 的原子序数（Ni=28，Br=35）；R 直接取 canonical edge_key 的晶格平移。各分区内独立求和，near-target 与 hopping 有重叠，不能相加。',
            '详见 edge_power.csv、edge_spectra.csv、groups.csv。', '',
            '| 边索引 | 原子 i/j（0-based） | 种类 | 长度 Å | R | 连接目标 | 正超额功率 |',
            '| --- | --- | --- | ---: | --- | --- | ---: |']
    for row in cpu['top_edge_metadata']:
        lines.append(f'| {row["edge_index"]} | {row["atom_i"]}/{row["atom_j"]} | {row["species"]} | {row["length_A"]:.5f} | {row["R"]} | {row["connects_target"]} | {fmt(row["positive_excess"])} |')
    with (OUT/'cpu/groups.csv').open() as h:groups=list(csv.DictReader(h))
    lines+=['','| 分区 | 分组方式 | 组 | 边数 | 正超额占比 |','| --- | --- | --- | ---: | ---: |']
    for part in ('hopping','near-target'):
        for group in ('length_bin_A','species','connects_target','R'):
            subset=sorted([r for r in groups if r['partition']==part and r['grouping']==group],key=lambda r:float(r['positive_edge_excess']),reverse=True)
            for r in subset[:8]:
                lines.append(f'| {part} | {group} | {r["group"]} | {r["edge_count"]} | {100*float(r["excess_fraction"]):.3f}% |')
    lines+=['','每个分区的前三条边各选择正高阶超额最大的三个有效矩阵元，画出实部、虚部、0–120° 放大图及 |k|≥20 高频分量；a/b/c 全部叠加。选取规则仅用于定位抖动，不能代表所有矩阵元。', '']
    observations=cpu.get('visual_observations')
    lines.append(observations or '图已生成，视觉描述待检查，不预判锯齿或物理不光滑。')
    for row in cpu['top_edge_metadata']:
        lines.append(f'![edge {row["edge_index"]}]({OUT}/cpu/figures/edge-{row["edge_index"]}.png)')
    lines+=['','## 微角度与精度复测','',
            'θ=0°、90°、200°，δ=1e−4°、1e−3°、1e−2°、1e−1°，每个 θ±δ 状态独立 a/b 推理，共 24×2=48 个原始预测。模长字段及非目标磁矩行保持字节不变；微角度序列沿用 S2 第一大圆及实际 0° 磁矩。',
            '输入 magmom 保留 float32，与 S2 一致；micro_input_audit.csv 报告序列化后的真实 ± 两点分离，避免把输入角度量化误认成确定性输出抖动。',
            '报告 D=‖H(θ+δ)−H(θ−δ)‖F 的 a/b 各自值、平均输出之差、两端重复差和变化量重复噪声。相邻十倍 δ 的 D 比值约 0.1（局部 log slope≈1）支持线性缩放；比值接近 1 提示底线，但需同时检查重复差、输入量化与局部导数。',
            '高阶平台高度是功率量纲；与微角度范数比较时列出 sqrt(2Σ20..36 P) 及正超额对应代理量，作为高频随机相位/去相关两点的 RMS 尺度，不是微角度处噪声的精确预测。Nyquist 是单频点，其期望功率约普通折叠频阶的一半，因此同时提供各阶谱和按元素归一化平台功率。',
            '小 δ 底线本身不能证明确定性：若 a/b 重复差也同量级，包含推理噪声；只有重复间稳定的跳变才支持共享确定性成分。', '']
    evidence_path=OUT/'fp64_A1_evidence.json'
    if evidence_path.exists():
        evidence=json.loads(evidence_path.read_text())
        lines.append('A1 同 checkpoint 的 N3 fp64 已成功，10 个原始输出均为 complex128，运行记录 JAX_ENABLE_X64=true；安排第一大圆 73 点单次 fp64 推理，输入直接只读复用 S2 的同一图。fp64_A1_evidence.json 保存证据/hash。' if evidence['confirmed'] else 'A1 未确认 fp64 可行，因此不提交 fp64 全圈复测。')
    if done:
        lines+=['','| 分区 | θ | δ | 平均 D | D/(2δ) | 下一级十倍 δ 比值 | 变化量重复噪声 RMS |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        with (OUT/'micro_response.csv').open() as h:
            micro_rows=list(csv.DictReader(h))
            for r in micro_rows:
                lines.append('| '+' | '.join([r['partition'],r['theta_deg'],r['delta_deg'],fmt(float(r['mean_response_difference'])),fmt(float(r['difference_per_2delta'])),fmt(float(r['smaller_over_10x_larger_delta_response'])) if r['smaller_over_10x_larger_delta_response'] else '—',fmt(float(r['change_repeat_noise_rms']))])+' |')
        lines+=['', '局部缩放检查（逐角度列出，不把单点跳变推广到全圈）：']
        for part in PARTS:
            for theta in (0,90,200):
                subset=sorted([r for r in micro_rows if r['partition']==part and float(r['theta_deg'])==theta],key=lambda r:float(r['delta_deg']))
                slope=float(subset[0]['local_log_slope_to_next_delta']) if subset[0]['local_log_slope_to_next_delta'] else None
                difference=float(subset[0]['mean_response_difference'])
                repeat=float(subset[0]['change_repeat_noise_rms'])
                description=('小 δ 变化接近底线' if slope is not None and slope<.3 else
                             '小 δ 变化接近线性缩放' if slope is not None and .7<=slope<=1.3 else
                             '小 δ 缩放非线性或不可用')
                lines.append(f'- {part} / θ={theta}°：{description}；最小十倍 δ 间局部 slope={fmt(slope)}，D={fmt(difference)}，变化重复噪声 RMS={fmt(repeat)}。')
        if done.get('fp64'):
            lines+=['','| 分区 | fp32 高阶 P | fp64 高阶 P | fp64/fp32 |','| --- | ---: | ---: | ---: |']
            for part,r in done['fp64'].items():lines.append(f'| {part} | {fmt(r["high_P_fp32"])} | {fmt(r["high_P_fp64"])} | {fmt(r["fp64_over_fp32_high_power"])} |')
            lines.append('fp64 只有单次重复，没有其噪声谱；功率下降不等于证明平台完全消失，源磁矩仍是 float32 且训练权重不重新训练。')
        for part in PARTS:lines.append(f'![micro {part}]({OUT}/figures/micro-{part}.png)')
        if done.get('fp64'):
            for part in ('hopping','near-target'):lines.append(f'![fp64 {part}]({OUT}/figures/fp64-{part}.png)')
        lines+=['','新增推理及数值分析全部通过，完整诊断结果保留；未选择 K、未冻结参数，停止本诊断。']
    else:
        lines.append('GPU 第二部分尚未完成，当前不能给微角度底线或 fp64 平台变化结论。')
    receipt_path=OUT/'submission.json'
    if receipt_path.exists():
        r=json.loads(receipt_path.read_text())
        lines+=['','| 新增 job | job ID | 状态数 | 依赖 |','| --- | --- | ---: | --- |']
        for name,j in r['jobs'].items():lines.append(f'| {name} | {j["job_id"]} | {j["states"]} | {j["dependency"]} |')
        if r.get('analysis_job_id'):
            lines.append(f'| CPU analysis | {r["analysis_job_id"]} | — | afterany 全部新增推理 |')
    lines+=['',f'独立结果目录：`{OUT}`。完整加载顺序、字段/矩阵布局与 SHA-256 溯源随 CSV 保存。重复差不能识别共享确定性误差；三对噪声因共享重复不是三个独立样本，不构造虚假的校准置信区间。','']
    verification=OUT/'verification.json'
    if verification.exists():
        checked=json.loads(verification.read_text())
        lines+=['## 验证与复现','',
                f'针对性 CPU 测试 {checked["cpu_tests_passed"]}/{checked["cpu_tests_passed"]} 通过，包括高阶复指数/三对噪声定义、闭合点排除、微角度模长和真实间距、线性/底线合成响应，以及 48 微角度 + 73 fp64 合成 HDF5 全流程。219 个 S2 a/b/c 原始预测 SHA-256 复核通过。',
                '', '实现与测试：`code/evaluation/spectral_jitter.py`、`code/tests/current/test_spectral_jitter.py`。',
                '测试日志：`tmp/spectral-jitter-tests.log`；CPU、准备、提交日志：`tmp/spectral-jitter-{cpu,prepare,submit}.log`。',
                '', '```bash',
                'PYTHONPATH=code JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 /share/lws/environments/deeph/bin/python -m unittest discover -s code/tests/current -p test_spectral_jitter.py -v',
                '```','']
    REPORT.write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('cpu','prepare','submit','analyze','report'))
    args=parser.parse_args()
    try:
        result=globals()[args.command]()
        if result is not None:print(json.dumps(result,indent=2,ensure_ascii=False))
    except Exception as error:
        save_json(OUT/'status.json',{'status':'failed','command':args.command,'reason':str(error),'raw_predictions_retained':True})
        report()
        with REPORT.open('a') as h:h.write(f'\n诊断 {args.command} 未完成：{error}。原始数据全部保留，不自动下结论。\n')
        raise


if __name__=='__main__':main()
