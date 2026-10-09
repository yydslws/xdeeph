from audit_support import *
import os,zipfile,time
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
G=None;Z=None
def initialize(source):
    global G,Z
    G=energy.geometry(source,0);Z=zipfile.ZipFile(source)
def one(task):
    source_index,sid,path=task
    if path:hb=pc.read_hdf5_blocks(path,G[0],G[1]);h=file_sha256(path)
    else:hb=pc.decode_graph_labels(read_npy(Z,f'{source_index}:label.npy'),G[6],G[0],G[1],G[5]);h=None
    vals,q=energy.eigens(hb,G,verify=False)
    return sid,vals,q,dict(structure_id=sid,path=path,sha256=h)
def main(kind,run=None):
    p=plan();prev=load(p['previous_plan']);reused=[];quality=[];provenance=[];tasks=[];allvalues={};start=time.time()
    if kind=='reference':
        dest=OUT/'dft';ids=[r['structure_id'] for r in p['all_structures']]
        with np.load(Path(prev['root'])/'reference/eigenvalues.npz') as z:
            for s,v in zip(z['structures'],z['eigenvalues']):allvalues[str(s)]=v;reused.append(str(s))
        tasks=[(r['source_index'],r['structure_id'],None) for r in p['all_structures'] if r['structure_id'] not in allvalues]
        assert len(tasks)==380
    else:
        m=next(m for m in p['models'] if m['run_id']==run);dest=Path(m['directory']);ids=list(map(str,load(p['split'])['train']))
        rt=load(dest/'runtime.json');assert rt['jax_enable_x64'] and all('cpu' in d.lower() for d in rt['devices'])
        with np.load(Path(m['previous_directory'])/'eigenvalues.npz') as z:
            for s,v in zip(z['structures'],z['eigenvalues']):
                if str(s) in ids:allvalues[str(s)]=v;reused.append(str(s))
        preds=list((dest/'outputs').glob('*/dft/*/hamiltonian_pred.h5'));ix={f.parent.name:str(f) for f in preds};assert len(ix)==280 and set(ix)==set(p['training_missing'])
        sourceix={r['structure_id']:r['source_index'] for r in p['all_structures']};tasks=[(sourceix[s],s,ix[s]) for s in p['training_missing']]
    assert not (dest/'eigenvalues.npz').exists()
    with ProcessPoolExecutor(max_workers=16,initializer=initialize,initargs=(p['source'],)) as pool:
        for count,(s,v,q,record) in enumerate(pool.map(one,tasks)):
            allvalues[s]=v;quality.append(dict(structure_id=s,**q));provenance.append(record)
            if count%20==0:print(kind,run or 'DFT',count+1,'/',len(tasks),round(time.time()-start,1),flush=True)
            progress=dest/'progress.json';tmp=dest/'progress.json.tmp';save(tmp,dict(completed=count+1,total_new=len(tasks),reused=len(reused),elapsed_seconds=time.time()-start));tmp.replace(progress)
    values=np.array([allvalues[s] for s in ids]);np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=values,structures=np.array(ids),k_fractional=energy.POINTS)
    save(dest/'spectra-quality.json',dict(CPU_only=True,elapsed_seconds=time.time()-start,reused_structures=reused,new_structures=len(tasks),quality=quality));write(dest/'prediction-provenance.csv',provenance)
    print(kind,run,'complete',flush=True)
if __name__=='__main__':main(*sys.argv[1:])
