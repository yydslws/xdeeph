from pathlib import Path
import sys,json,zipfile,io
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from common.paths import file_sha256
from evaluation.smoothness.score import npy
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.spectral_s2 import output_index
m=json.loads((OUT/'manifest.json').read_text());audit=[];order=[];inventory=[]
for j in m['jobs']:
    d=Path(j['directory']);assert json.loads((d/'exit.json').read_text())['returncode']==0
    profile=m['profiles'][j['profile']];b=np.load(d/'raw-batch-00.npz');raw=np.load(d/'raw-predict-00.npz')['value'];assert raw.dtype==np.complex128
    recover=b['edge_sort_recover_index'];files=output_index(d,[r['state_id'] for r in profile['records']])
    with zipfile.ZipFile(profile['graph']) as z:
        mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'))
        for gid,record in enumerate(profile['records']):
            nr=np.flatnonzero(b['global_batch']==gid);er=np.flatnonzero(b['global_edges_batch']==gid)
            for key in ['x','magmom']:assert np.array_equal(b[key][nr],npy(z,f'{gid}:{key}.npy').astype(b[key].dtype))
            for key in ['label','mask','edge_key','edge_attr']:assert np.array_equal(b[key][recover][er],npy(z,f'{gid}:{key}.npy').astype(b[key].dtype))
            edges=b['edge_index'][:,recover][:,er];assert np.all(b['global_batch'][edges]==gid)
            assert np.array_equal(np.searchsorted(nr,edges),npy(z,f'{gid}:edge_index.npy'))
            keys=npy(z,f'{gid}:edge_key.npy');sm=npy(z,f'{gid}:shape_mask.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in npy(z,f'{gid}:x.npy')])
            blocks=decode_graph_labels(raw[recover][er],sm,keys,counts,common);lookup={tuple(k):i for i,k in enumerate(keys)}
            sym=[(v+blocks[lookup[(-k[0],-k[1],-k[2],k[4],k[3])]].conj().T)/2 for k,v in zip(keys,blocks)]
            saved=read_hdf5_blocks(files[record['state_id']],keys,counts);maxdiff=max(float(np.max(abs(u-v))) for u,v in zip(sym,saved));assert maxdiff<1e-10
            audit.append({'job':j['name'],'structure_id':record['state_id'],'source_id':record['source_id'],'physical_fields_match_archive':True,'edges_within_structure':True,'raw_symmetrized_to_saved_max_abs':maxdiff})
            path=files[record['state_id']];inventory.append({'job':j['name'],'structure_id':record['state_id'],'path':str(path),'sha256':file_sha256(path)})
    if j['task']=='T2':
        nodeids=[]
        for x in b['global_batch']:
            if int(x)>=0 and int(x) not in nodeids:nodeids.append(int(x))
        actual=[profile['records'][i]['source_id'] for i in nodeids]
        controlled=json.loads((d/'loader-api.json').read_text()).get('controlled_input_order',False)
        order.append({'job':j['name'],'requested_order':[r['source_id'] for r in profile['records']],'actual_node_order':actual,'controlled':controlled})
        if 'ordered' in j['name'] or j['profile']!='pair-32':assert actual==[r['source_id'] for r in profile['records']],j['name']
for p,h in m['protected_sha256'].items():assert file_sha256(p)==h,p
for p in m['profiles'].values():assert file_sha256(p['graph'])==p['sha256']
for t in ['T1','T2','T3','T4','T5','T6']:assert (OUT/(t+'-complete.json')).exists()
for filename,result in [('forward-audit.json',audit),('T2-order-audit.json',order),('output-inventory.json',inventory),('acceptance.json',{'status':'passed','protected_files_unchanged':len(m['protected_sha256']),'new_input_graphs_verified':len(m['profiles']),'predictions_verified':len(inventory),'input_fields_and_intrastructure_edges_verified':len(audit),'analysis_device':'CPU','training_updates':0,'max_raw_symmetrized_vs_saved_abs':max(x['raw_symmetrized_to_saved_max_abs'] for x in audit)})]:
    (OUT/filename).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'protected_files':len(m['protected_sha256']),'predictions':len(inventory),'status':'passed'}))
