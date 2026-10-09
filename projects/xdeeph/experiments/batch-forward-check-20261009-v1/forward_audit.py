from pathlib import Path
import sys,json,zipfile,io
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.smoothness.score import npy
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.spectral_s2 import output_index

def main():
    m=json.loads((OUT/'manifest.json').read_text());rows=[]
    for job in m['jobs']:
        directory=Path(job['directory'])
        if (directory/'reuse-from.json').exists():directory=Path(json.loads((directory/'reuse-from.json').read_text())['directory'])
        profile=m['profiles'][job['profile']];records=profile['records']
        if not (directory/'runtime.json').exists():continue
        files=output_index(directory,[r['state_id'] for r in records])
        with zipfile.ZipFile(profile['graph']) as source:
            mapping=np.load(io.BytesIO(source.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
            common=int(npy(source,'__info__:common_orbital_num.npy'))
            for path in sorted(directory.glob('raw-batch-*.npz')):
                suffix=path.stem.removeprefix('raw-batch-')
                if not (directory/f'raw-predict-{suffix}.npz').exists():continue
                b=np.load(path);raw=np.load(directory/f'raw-predict-{suffix}.npz')['leaf_0'];recover=b['edge_sort_recover_index']
                for gid in np.unique(b['global_edges_batch']):
                    if gid<0:continue
                    gid=int(gid);edge_rows=np.flatnonzero(b['global_edges_batch']==gid);node_rows=np.flatnonzero(b['global_batch']==gid)
                    r=records[gid];sid=r['state_id'];keys=npy(source,f'{gid}:edge_key.npy');sm=npy(source,f'{gid}:shape_mask.npy');mask=npy(source,f'{gid}:mask.npy')&sm
                    counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(source,f'{gid}:x.npy')])
                    equality={}
                    for field in ('label','mask','edge_key','edge_attr'):
                        actual=b[field][recover][edge_rows];expected=npy(source,f'{gid}:{field}.npy').astype(actual.dtype)
                        equality[field]=bool(np.array_equal(actual,expected));assert equality[field],(job['name'],field)
                    for field in ('x','magmom'):
                        actual=b[field][node_rows];expected=npy(source,f'{gid}:{field}.npy').astype(actual.dtype)
                        equality[field]=bool(np.array_equal(actual,expected));assert equality[field],(job['name'],field)
                    global_edges=b['edge_index'][:,recover][:,edge_rows]
                    local_edges=np.searchsorted(node_rows,global_edges)
                    assert np.array_equal(local_edges,npy(source,f'{gid}:edge_index.npy'))
                    assert np.all(b['global_batch'][global_edges]==gid)
                    raw_blocks=decode_graph_labels(raw[recover][edge_rows],sm,keys,counts,common)
                    labels=decode_graph_labels(npy(source,f'{gid}:label.npy'),sm,keys,counts,common)
                    masks=decode_graph_labels(mask.astype(np.complex128),sm,keys,counts,common)
                    valid=np.concatenate([v.ravel().real.astype(bool) for v in masks])
                    flatten=lambda blocks:np.concatenate([v.ravel() for v in blocks])
                    raw_values=flatten(raw_blocks);lab_values=flatten(labels)
                    final=flatten(read_hdf5_blocks(files[sid],keys,counts))
                    lookup={tuple(key):i for i,key in enumerate(keys)}
                    sym=[]
                    for i,key in enumerate(keys):
                        rev=(-key[0],-key[1],-key[2],key[4],key[3]);sym.append((raw_blocks[i]+raw_blocks[lookup[rev]].conj().T)*.5)
                    sym_values=flatten(sym)
                    rows.append(dict(job=job['name'],source_id=r['source_id'],structure_id=sid,batch_call=suffix,physical_inputs_exact_after_dtype_cast=equality,edges_stay_within_structure=True,raw_forward_DFT_MAE=float(np.mean(abs(raw_values[valid]-lab_values[valid]))),raw_forward_to_saved_MAE=float(np.mean(abs(raw_values[valid]-final[valid]))),symmetrized_raw_to_saved_MAE=float(np.mean(abs(sym_values[valid]-final[valid]))),symmetrized_raw_to_saved_max=float(np.max(abs(sym_values[valid]-final[valid])))))
    (OUT/'forward-audit.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
