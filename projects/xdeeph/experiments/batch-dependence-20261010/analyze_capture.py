from pathlib import Path
import sys,json,csv
import numpy as np
OUT=Path(__file__).resolve().parent
def main():
    caps=[json.loads((OUT/'T5'/f'n{n}'/'capture.json').read_text()) for n in [1,2]]
    batches=[np.load(OUT/'T5'/f'n{n}'/'batch.npz') for n in [1,2]]
    selectors=[]
    for b in batches:
        N=len(b['x']);E=len(b['global_edges_batch']);sorted_groups=b['global_edges_batch'][b['edge_sort_index']]
        # Model data is sorted with hopping first and onsite last.
        edge_keys=b['edge_key'];is_on=(edge_keys[:,:3]==0).all(1)&(edge_keys[:,3]==edge_keys[:,4])
        assert is_on[-N:].all() and not (is_on[:-N]&(sorted_groups[:-N]>=0)).any()
        selectors.append({N:np.flatnonzero(b['global_batch']==0),E:np.flatnonzero(sorted_groups==0),E-N:np.flatnonzero(sorted_groups[:-N]==0)})
    maps=[{tuple(r['path']):r for r in c['records']} for c in caps]
    rows=[];by_module={}
    for path,a in maps[0].items():
        if path not in maps[1]:continue
        b=maps[1][path];u=np.load(a['file'],mmap_mode='r');v=np.load(b['file'],mmap_mode='r');mode='shared'
        if u.ndim and u.shape[0] in selectors[0] and v.ndim and v.shape[0] in selectors[1] and u.shape[1:]==v.shape[1:]:
            u=u[selectors[0][u.shape[0]]];v=v[selectors[1][v.shape[0]]];mode='structure_0'
        elif u.shape!=v.shape:
            rows.append({'path':'/'.join(path),'comparison':'unmatched_shape','relative_difference':None,'delta_norm':None,'reference_norm':None});continue
        if u.shape!=v.shape:raise ValueError((path,u.shape,v.shape))
        if u.dtype.kind not in 'fcui':continue
        d=float(np.linalg.norm(np.asarray(v)-np.asarray(u)));h=float(np.linalg.norm(u));r=d/h if h else (0 if d==0 else float('inf'))
        rows.append({'path':'/'.join(path),'comparison':mode,'relative_difference':r,'delta_norm':d,'reference_norm':h})
        if '__call__' in path:
            ci=path.index('__call__');key='/'.join(path[:ci]);occurrence=int(path[ci+2])
            old=by_module.get((key,occurrence),(0.,0.));by_module[key,occurrence]=(old[0]+d*d,old[1]+h*h)
    ordered=[]
    occurrences={}
    for item in caps[0]['order']:
        if item['method']!='__call__':continue
        path=item['path'];occurrence=occurrences.get(path,0);occurrences[path]=occurrence+1
        if (path,occurrence) not in by_module:continue
        d,h=by_module[path,occurrence];ordered.append({**item,'occurrence':occurrence,'relative_difference':float(np.sqrt(d/h)) if h else (0 if d==0 else float('inf')),'delta_norm':float(np.sqrt(d)),'reference_norm':float(np.sqrt(h))})
    first=next((r for r in ordered if r['relative_difference']>1e-10),None)
    validation=[]
    import sys,zipfile,io
    sys.path.insert(0,'/share/lws/projects/xdeeph/code')
    from evaluation.physical_consistency import decode_graph_labels
    from evaluation.smoothness.score import npy
    manifest=json.loads((OUT/'manifest.json').read_text())
    for n in [1,2]:
        r=np.load(OUT/'T5'/f'n{n}'/'output.npy');standard=np.load(OUT/'jobs'/f'A-n{n}'/'raw-predict-00.npz')['value']
        batch=batches[n-1];recover=batch['edge_sort_recover_index'];er=np.flatnonzero(batch['global_edges_batch']==0)
        with zipfile.ZipFile(manifest['profiles'][f'n{n}']['graph']) as z:
            keys=npy(z,'0:edge_key.npy');sm=npy(z,'0:shape_mask.npy');mask=npy(z,'0:mask.npy')&sm
            mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in npy(z,'0:x.npy')]);common=int(npy(z,'__info__:common_orbital_num.npy'))
            blocks=decode_graph_labels(r[recover][er],sm,keys,counts,common);sblocks=decode_graph_labels(standard[recover][er],sm,keys,counts,common);valid=[x.real.astype(bool) for x in decode_graph_labels(mask.astype(np.complex128),sm,keys,counts,common)]
            lookup={tuple(k):i for i,k in enumerate(keys)};sym=[(v+blocks[lookup[(-k[0],-k[1],-k[2],k[4],k[3])]].conj().T)/2 for k,v in zip(keys,blocks)]
            a=np.concatenate([u[v] for u,v in zip(sym,valid)]);b=np.concatenate([u[v] for u,v in zip(sblocks,valid)])
        validation.append({'n':n,'capture_unsymmetrized_vs_standard_relative':float(np.linalg.norm(r-standard)/np.linalg.norm(standard)),'capture_vs_standard_relative':float(np.linalg.norm(a-b)/np.linalg.norm(b)),'max_abs':float(np.max(abs(a-b)))})
        print('capture validation',validation[-1],flush=True)
        assert validation[-1]['capture_vs_standard_relative']<1e-10
    for name,data in [('T5-leaves.csv',rows),('T5-forward-order.csv',ordered)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    result={'status':'complete','capture_api':'Flax NNX capture with public __call__ sow wrappers; Linen capture_intermediates=True unsupported; automatic method_outputs has staticmethod incompatibility','threshold':1e-10,'first_difference':first,'forward_modules':ordered,'validation':validation,'source_decrypted_or_decompiled':False}
    (OUT/'T5-complete.json').write_text(json.dumps(result,indent=2)+'\n')
    p=json.loads((OUT/'progress.json').read_text());p['T5']='complete';(OUT/'progress.json').write_text(json.dumps(p,indent=2)+'\n')
    print(json.dumps({'first_difference':first,'validation':validation},indent=2))
if __name__=='__main__':main()
