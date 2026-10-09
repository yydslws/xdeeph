"""CPU-only full generalized spectra; fixed-filling diagnostics follow separately."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,zipfile,importlib.util,csv,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';sys.path.insert(0,str(ROOT/'code'))
from evaluation import physical_consistency as pc
from evaluation.directional_benchmark_inputs import read_npy
from common.paths import file_sha256
spec=importlib.util.spec_from_file_location('existing_energy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
G=None;Z=None
def initialize(graph):
    global G,Z
    G=old.geometry(graph,0);Z=zipfile.ZipFile(graph)
def one(task):
    i,sid,path=task
    if path:
        hb=pc.read_hdf5_blocks(path,G[0],G[1]);digest=file_sha256(path)
    else:
        label=read_npy(Z,f'{i}:label.npy');hb=pc.decode_graph_labels(label,G[6],G[0],G[1],G[5]);digest=None
    values,q=old.eigens(hb,G,verify=i==0)
    return i,values,q,dict(structure_id=sid,path=path,sha256=digest)
def main(kind,run=None):
    plan=json.loads((C/'plan.json').read_text());ids=[r['structure_id'] for r in plan['structures']];out=Path(plan['root']);tasks=[]
    if kind=='reference':
        dest=out/'reference';workers=8;tasks=[(i,s,None) for i,s in enumerate(ids)]
    else:
        m=next(m for m in plan['models'] if m['run_id']==run);dest=Path(m['directory']);workers=4
        runtime=json.loads((dest/'runtime.json').read_text());assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
        predictions=list((dest/'outputs').glob('*/dft/*/hamiltonian_pred.h5'));index={p.parent.name:str(p) for p in predictions};assert len(index)==120 and set(index)==set(ids)
        tasks=[(i,s,index[s]) for i,s in enumerate(ids)]
    assert not (dest/'eigenvalues.npz').exists()
    values=np.empty((120,16,936));quality=[];provenance=[];start=time.time()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(plan['graph'],)) as pool:
        for count,(i,v,q,p) in enumerate(pool.map(one,tasks)):
            values[i]=v;quality.append(dict(index=i,**q));provenance.append(p)
            if count%10==0:print(kind,run or 'DFT',count+1,'of120',round(time.time()-start,1),'seconds',flush=True)
            (dest/'spectra-progress.json').write_text(json.dumps(dict(completed=count+1,total=120,elapsed_seconds=time.time()-start))+'\n')
    np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=values,structures=np.asarray(ids),k_fractional=np.asarray(plan['k_fractional']))
    (dest/'spectra-quality.json').write_text(json.dumps(dict(CPU_only=True,quality=quality,elapsed_seconds=time.time()-start),indent=2)+'\n')
    with (dest/'prediction-provenance.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(provenance[0]));w.writeheader();w.writerows(provenance)
    print(kind,run,'complete',time.time()-start,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
