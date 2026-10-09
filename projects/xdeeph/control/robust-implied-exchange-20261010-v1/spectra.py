from task import *
from concurrent.futures import ProcessPoolExecutor
import time,h5py
from evaluation import physical_consistency as pc
energy=module('reused_energy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py')
G=None
def initialize(graph):
    global G
    G=energy.geometry(graph,0)
def one(task):
    sid,path,verify=task
    with h5py.File(path) as f:assert f['entries'].dtype==np.dtype('complex128')
    hb=pc.read_hdf5_blocks(path,G[0],G[1]);v,q=energy.eigens(hb,G,verify=verify)
    return sid,v,q,dict(structure_id=sid,path=str(path),sha256=sha(path),dtype='complex128')
def main(label):
    m=entry(label);dest=Path(m['directory']);start=time.time()
    import zipfile
    with zipfile.ZipFile(m['graph']) as z:ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')))
    paths=list((dest/'outputs').glob('*/dft/*/hamiltonian_pred.h5'));ix={p.parent.name:p for p in paths}
    assert set(ix)==set(ids) and len(paths)==len(ids)
    values={};quality=[];provenance=[]
    with ProcessPoolExecutor(max_workers=8,initializer=initialize,initargs=(m['graph'],)) as pool:
        for count,(sid,v,q,record) in enumerate(pool.map(one,[(s,ix[s],i==0) for i,s in enumerate(ids)])):
            values[sid]=v;quality.append(dict(structure_id=sid,**q));provenance.append(record)
            if count%20==0:print(label,count+1,'/',len(ids),round(time.time()-start,1),'seconds',flush=True)
            tmp=dest/'spectra-progress.tmp';tmp.write_text(json.dumps(dict(completed=count+1,total=len(ids),elapsed_seconds=time.time()-start)));tmp.replace(dest/'spectra-progress.json')
    np.savez_compressed(dest/'new-eigenvalues.npz',eigenvalues=np.array([values[s] for s in ids]),structures=np.array(ids),k_fractional=energy.POINTS)
    write(dest/'prediction-provenance.csv',provenance)
    save(dest/'spectra-quality.json',dict(CPU_only=True,new_structures=len(ids),elapsed_seconds=time.time()-start,quality=quality))
if __name__=='__main__':main(sys.argv[1])
