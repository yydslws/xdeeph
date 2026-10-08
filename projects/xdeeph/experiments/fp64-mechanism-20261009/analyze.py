from pathlib import Path
import sys, json, csv, zipfile, argparse, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
sys.path.insert(0,'/share/lws/projects/xdeeph/code')
import numpy as np
import h5py
from evaluation.a3_fp64 import read, rows
from evaluation.spectral_s2 import write_csv, save_json, output_index
from evaluation.smoothness.score import npy, partitions
from evaluation.directional_benchmark_inputs import to_cartesian, tangent_basis
from common.paths import file_sha256
ROOT=Path('/share/lws/projects/xdeeph'); OUT=Path(__file__).parent

def snapshot():
    paths=[ROOT/'HANDOFF.md']+list((ROOT/'results/summaries/se-taylor-v1-fp64').rglob('*'))
    for item in read(ROOT/'control/a3-fp64-20261009/a3-plan.json')['models']:
        paths.extend(Path(item['out']).glob('*.csv'));paths.append(Path(item['out'])/'manifest.json')
    saved={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths if p.is_file()}
    save_json(OUT/'old-file-inventory.json',saved)
    save_json(OUT/'protected-hashes.json',{str(p):file_sha256(p) for p in [ROOT/'HANDOFF.md']+list((ROOT/'results/summaries/se-taylor-v1-fp64').rglob('*.csv'))+list((ROOT/'results/summaries/se-taylor-v1-fp64').rglob('*.md'))})

def verify():
    s=read(OUT/'old-file-inventory.json')
    bad=[p for p,v in s.items() if not Path(p).exists() or [Path(p).stat().st_size,Path(p).stat().st_mtime_ns]!=v]
    assert not bad,bad
    for p,h in read(OUT/'protected-hashes.json').items():assert file_sha256(p)==h
    save_json(OUT/'preservation-check.json',{'old_files_unchanged':len(s),'handoff_unchanged':True})

def fit(values,s):
    scale=max(abs(s));u=s/scale;d=np.column_stack([u,u*u,u*u*u]);c=np.linalg.lstsq(d,values,rcond=None)[0]
    return values-d@c,c,d

def load(m,sid):
    rec=m['combined_records']; z=zipfile.ZipFile(m['combined_graph']);i=next(i for i,r in enumerate(rec) if r['source_id']==sid and r['profile']=='zero')
    ei,ea,ek,sm,mask,x=[npy(z,f'{i}:{f}.npy') for f in ('edge_index','edge_attr','edge_key','shape_mask','mask','x')]
    valid=sm&mask;target=next(s['target_magnetic_atom'] for s in m['structures'] if s['structure_id']==sid)
    parts=partitions(ei,ea,ek);parts.pop('nearest_neighbor');near=((ei[0]==target)|(ei[1]==target))&parts['full_canonical']
    species=x.reshape(len(x),-1)[:,0];hetero=((species[ei[0]]==({'CrI3':24,'NiBr2':28}[m['material']]))&(species[ei[1]]==({'CrI3':53,'NiBr2':35}[m['material']])))|((species[ei[1]]==({'CrI3':24,'NiBr2':28}[m['material']]))&(species[ei[0]]==({'CrI3':53,'NiBr2':35}[m['material']])))
    parts.update({'near-target':near,'target-heterobond':near&hetero,'other-hopping':parts['hopping']&~(near&hetero)})
    center_m=to_cartesian(npy(z,f'{i}:magmom.npy'))[target]
    ids={r['state_id']:j for j,r in enumerate(rec)}
    directory=Path(m['job_dir']) if 'job_dir'in m else Path(m['combined_graph']).parents[3]/'jobs'/m['formal_row']['run_id']/'combined'
    index=output_index(directory,[r['state_id'] for r in rec])
    with h5py.File(index[rec[i]['state_id']]) as h:
        bounds=h['chunk_boundaries'][:];assert np.array_equal(h['atom_pairs'][:],ek);center=h['entries'][:];assert center.dtype==np.complex128
    packedvalid=np.concatenate([valid[e,np.flatnonzero(sm[e])] for e in range(len(ek))])
    edgeid=np.repeat(np.arange(len(ek)),np.diff(bounds));where={p:np.flatnonzero(packedvalid&v[edgeid]) for p,v in parts.items()}
    result=[]
    for direction in ('tangent_1','tangent_2'):
        rs=sorted([r for r in rec if r['source_id']==sid and r.get('direction')==direction],key=lambda r:(float(r['absolute_step']),int(r['sign'])))
        values=[];s=[];actual=[];vectors=[]
        for r in rs:
            with h5py.File(index[r['state_id']]) as h:
                assert h['entries'].dtype==np.complex128;assert np.array_equal(h['atom_pairs'][:],ek);values.append(h['entries'][:]-center)
            vec=to_cartesian(npy(z,f'{ids[r["state_id"]]}:magmom.npy'))[target]
            vectors.append(vec-center_m);s.append(r['sign']*r['absolute_step']);actual.append(r['sign']*np.linalg.norm(vec-center_m))
        result.append((direction,np.stack(values),np.array(s),np.array(actual),np.stack(vectors),where))
    z.close();return result

def partition():
    detail=[];models=[]
    for item in read(ROOT/'control/a3-fp64-20261009/a3-plan.json')['models']:
        m=read(Path(item['out'])/'manifest.json');m['material']=item['material']
        for st in m['structures']:
            for direction,v,s,a,vec,where in load(m,st['structure_id']):
                residual,_,_=fit(v,s)
                for p,w in where.items():
                    R=float(np.linalg.norm(residual[:,w]));S=float(np.linalg.norm(v[:,w]));detail.append({'material':item['material'],'run_id':item['run_id'],'structure_id':st['structure_id'],'direction':direction,'partition':p,'DTR':R/(S+1e-12),'R':R,'response':S,'residual_squared':R*R,'response_squared':S*S,'elements':len(w)})
        subset=[r for r in detail if r['run_id']==item['run_id'] and r['material']==item['material']]
        for p in sorted({r['partition'] for r in subset}):
            a=[r for r in subset if r['partition']==p];assert len(a)==8
            models.append({'material':item['material'],'run_id':item['run_id'],'partition':p,'DTR':np.mean([r['DTR'] for r in a]),'R':np.mean([r['R'] for r in a]),'mean_residual_squared':np.mean([r['residual_squared'] for r in a]),'mean_response_squared':np.mean([r['response_squared'] for r in a])})
        print('partition',item['material'],item['run_id'],flush=True)
    write_csv(OUT/'partition-directions.csv',detail);write_csv(OUT/'partition-models.csv',models)
    paired=[]
    for a in models:
        if a['run_id'].endswith('-long'):continue
        b=next(r for r in models if r['material']==a['material'] and r['run_id']==a['run_id']+'-long' and r['partition']==a['partition'])
        fulla=next(r for r in models if r['material']==a['material'] and r['run_id']==a['run_id'] and r['partition']=='full_canonical')
        fullb=next(r for r in models if r['material']==a['material'] and r['run_id']==a['run_id']+'-long' and r['partition']=='full_canonical')
        delta=b['mean_residual_squared']-a['mean_residual_squared'];total=fullb['mean_residual_squared']-fulla['mean_residual_squared']
        paired.append({'material':a['material'],'pair':a['run_id'],'partition':a['partition'],'DTR_short':a['DTR'],'DTR_long':b['DTR'],'DTR_change_pct':100*(b['DTR']/a['DTR']-1),'delta_mean_R_squared':delta,'share_of_full_delta_R_squared':delta/total if total else None})
    write_csv(OUT/'partition-pairs.csv',paired)
    official=rows(ROOT/'results/summaries/se-taylor-v1-fp64/models.csv');print('official fields',official[0].keys())
    save_json(OUT/'step1-complete.json',{'models':24,'directions':192,'partitions':6})

def quantization():
    detail=[]
    for item in read(ROOT/'control/a3-fp64-20261009/a3-plan.json')['models']:
        if item['material']!='CrI3':continue
        m=read(Path(item['out'])/'manifest.json');m['material']='CrI3'
        for st in m['structures']:
            for dr,v,s,a,vec,where in load(m,st['structure_id']):
                v=v[:,where['full_canonical']];rn,c,d=fit(v,s);ra,_,_=fit(v,a);S=np.linalg.norm(v)
                u=s/max(abs(s));ua=a/max(abs(s));pol=lambda t:t+.3*t*t+.1*t*t*t
                syn=pol(ua)[:,None];synres,_,_=fit(syn,s);corr,_,_=fit(syn,a)
                # Calibrated smooth cubic surrogate: evaluate fitted nominal cubic at actual serialized signed chords.
                da=np.column_stack([ua,ua**2,ua**3]);surrogate=da@c;qr=surrogate-d@np.linalg.lstsq(d,surrogate,rcond=None)[0]
                E=da-d;P=np.eye(6)-d@np.linalg.pinv(d)
                rel=np.linalg.norm(qr)/(np.linalg.norm(surrogate)+1e-12)
                # Bound for this explicitly specified surrogate, not arbitrary smooth functions.
                bound=np.linalg.norm(P@E,2)*np.linalg.norm(c)/(np.linalg.norm(surrogate)+1e-12)
                detail.append({'run_id':item['run_id'],'structure_id':st['structure_id'],'direction':dr,'DTR_nominal':np.linalg.norm(rn)/(S+1e-12),'DTR_actual':np.linalg.norm(ra)/(S+1e-12),'synthetic_unit_cubic_DTR':np.linalg.norm(synres)/np.linalg.norm(syn),'synthetic_actual_refit_DTR':np.linalg.norm(corr)/np.linalg.norm(syn),'calibrated_cubic_quantization_DTR':rel,'calibrated_cubic_bound':bound,'max_absolute_step_error':max(abs(a-s)),'max_relative_step_error':max(abs((a-s)/s))})
        print('quantization',item['run_id'],flush=True)
    write_csv(OUT/'quantization-directions.csv',detail)
    models=[]
    for run in dict.fromkeys(r['run_id'] for r in detail):
        a=[r for r in detail if r['run_id']==run];models.append({'run_id':run,**{k:float(np.mean([r[k] for r in a])) for k in a[0] if k not in ('run_id','structure_id','direction')}})
    write_csv(OUT/'quantization-models.csv',models);save_json(OUT/'step2-complete.json',{'models':12,'directions':96,'actual_coordinate':'signed serialized Cartesian chord from unchanged zero moment','bound_scope':'calibrated specified smooth cubic only; no universal bound without derivative bounds'})

if __name__=='__main__':
    globals()[sys.argv[1]]()
