from pathlib import Path
import sys, json, csv, zipfile, io
import numpy as np
import h5py
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy
from evaluation.spectral_s2 import output_index
from common.paths import file_sha256

def main():
    partial='--partial' in sys.argv
    m=json.loads((OUT/'manifest.json').read_text());labels={};valids={};geoms={};rows=[];pred={}
    for profile,p in m['profiles'].items():
        with zipfile.ZipFile(p['graph']) as z:
            mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
            common=int(npy(z,'__info__:common_orbital_num.npy'))
            for i,r in enumerate(p['records']):
                sm=npy(z,f'{i}:shape_mask.npy');mask=npy(z,f'{i}:mask.npy');keys=npy(z,f'{i}:edge_key.npy')
                counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(z,f'{i}:x.npy')])
                lab=decode_graph_labels(npy(z,f'{i}:label.npy'),sm,keys,counts,common)
                vm=decode_graph_labels((sm&mask).astype(np.complex128),sm,keys,counts,common)
                key=(profile,r['state_id']);labels[key]=np.concatenate([v.ravel() for v in lab]);valids[key]=np.concatenate([v.ravel().real.astype(bool) for v in vm]);geoms[key]=(keys,counts)
    for job in m['jobs']:
        p=m['profiles'][job['profile']];directory=Path(job['directory'])
        if partial and (directory/'reuse-from.json').exists():
            directory=Path(json.loads((directory/'reuse-from.json').read_text())['directory'])
        if partial and not (directory/'runtime.json').exists(): continue
        files=output_index(directory,[r['state_id'] for r in p['records']])
        runtime=json.loads((directory/'runtime.json').read_text());assert runtime['jax_enable_x64']==(job['precision']=='fp64')
        for i,r in enumerate(p['records']):
            key=(job['profile'],r['state_id']);keys,counts=geoms[key]
            with h5py.File(files[r['state_id']]) as h:
                dtype=str(h['entries'].dtype)
            assert dtype==('complex128' if job['precision']=='fp64' else 'complex64')
            value=np.concatenate([v.ravel() for v in read_hdf5_blocks(files[r['state_id']],keys,counts)]);assert np.all(np.isfinite(value))
            valid=valids[key];delta=(value-labels[key])[valid];pred[job['name'],i]=value[valid]
            rows.append(dict(model=job['run_id'],precision=job['precision'],batch_size=job['batch_size'],position=i+1,source_id=r['source_id'],structure_id=r['state_id'],DFT_MAE_complex_modulus=float(np.mean(abs(delta))),DFT_MAE_real_imag_average=float(np.mean(abs(delta.real)+abs(delta.imag))/2),valid_elements=len(delta),output_dtype=dtype,output_path=str(files[r['state_id']]),output_sha256=file_sha256(files[r['state_id']])))
    comparisons=[]
    for job in m['jobs']:
        if (job['name'],0) not in pred: continue
        pairs=[(0,2),(1,3)] if job['profile']=='mixed' else [(0,1)]
        for i,j in pairs:
            a,b=pred[job['name'],i],pred[job['name'],j]
            comparisons.append(dict(model=job['run_id'],precision=job['precision'],batch_size=job['batch_size'],positions=f'{i+1},{j+1}',prediction_MAE=float(np.mean(abs(a-b))),prediction_max_abs=float(np.max(abs(a-b))),different_elements=int(np.count_nonzero(a!=b)),exactly_equal=bool(np.array_equal(a,b))))
    if not partial:
        assert len(rows)==28
        for path,digest in m['protected_sha256'].items():assert file_sha256(path)==digest,path
    prefix='partial-' if partial else ''
    for filename,data in [('mae.csv',rows),('duplicate-comparison.csv',comparisons)]:
        with (OUT/(prefix+filename)).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={'rows':rows,'comparisons':comparisons,'protected_files_unchanged':len(m['protected_sha256']),'metric':'Mean complex modulus error over all valid spinful Hamiltonian entries; original native H units, no conversion','analysis_device':'CPU'}
    (OUT/(prefix+'analysis.json')).write_text(json.dumps(summary,indent=2));print(json.dumps({'rows':[{k:v for k,v in r.items() if k in ('model','precision','batch_size','position','DFT_MAE_complex_modulus')} for r in rows],'comparisons':comparisons},indent=2))
if __name__=='__main__':main()
