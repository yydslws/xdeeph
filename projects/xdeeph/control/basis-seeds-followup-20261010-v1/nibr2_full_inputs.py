"""Isolated CPU inference and scoring for the explicitly requested wide pilot."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
import csv, hashlib, itertools, json, shutil, subprocess, sys, tomllib, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path('/share/lws/projects/xdeeph')
C = ROOT/'control/dtr-seed-variance-20261010-v1'
OUT = Path('/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2')
sys.path.insert(0,str(ROOT/'code'))
from evaluation.smoothness.inputs import graph_fields, npy, npy_bytes, digest, rotate
from evaluation.directional_benchmark_inputs import to_cartesian, from_cartesian, tangent_basis
from evaluation.smoothness.score import unpack, partitions, masked
from evaluation.smoothness.metrics import taylor_residual, frobenius, signal_to_noise

PROTOCOL = 'se-taylor-v1-fp64-x64in-wide'
SEEDS = [42,43,44]
DATA = 'NiBr2-wide'
STEPS = [5.,10.,20.]
AZIMUTHS = [0.,45.,90.,135.]

def read(p): return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(p,rr):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)

def build_graph(item):
    sid,source_index,sigma,source,selection = item
    directory = OUT/'inputs'/sid
    graph = directory/'graph'/f'{DATA}.infer-HSwithM.memory.npz'
    graph.parent.mkdir(parents=True,exist_ok=False)
    fields = graph_fields('HSwithM')
    with zipfile.ZipFile(source) as z:
        arrays = {f:npy(z,f'{source_index}:{f}.npy') for f in fields}
        metadata = {i.filename:z.read(i) for i in z.infolist() if not i.filename.split(':',1)[0].isdigit() and not i.filename.startswith(('__num_graphs__','__info__:node_num_list','__info__:edge_num_list','__info__:structure_num','__info__:all_structure_id'))}
    assert str(arrays['structure_id'])==sid
    base = arrays['magmom'].astype(np.float64)
    vectors = to_cartesian(base)
    magnetic = np.flatnonzero((base[:,0]==1)&(base[:,1]>1e-12))
    assert len(magnetic)==9
    records=[]
    for rep in ['a','b','c']:
        records.append(dict(state_id=f'{sid}__wide-zero-{rep}',kind='zero',magmom=base.copy()))
    max_magnitude_error,max_chord_error = 0.,0.
    for atom in magnetic:
        _,t1,t2 = tangent_basis(vectors[atom])
        for az in AZIMUTHS:
            tangent = np.cos(np.deg2rad(az))*t1 + np.sin(np.deg2rad(az))*t2
            for multiplier,sign in itertools.product(STEPS,[-1,1]):
                chord = 2*np.linalg.norm(vectors[atom])*np.sin(np.deg2rad(multiplier)/2)
                assert 0<chord<2*np.linalg.norm(vectors[atom])
                changed = vectors.copy()
                changed[atom],angle = rotate(vectors[atom],tangent,chord,sign)
                spherical = from_cartesian(base,changed)
                m=base.copy();m[atom,1:]=spherical[atom,1:]
                # Preserve original magnitude exactly; only selected spherical angles change.
                m[atom,1]=base[atom,1]
                assert np.array_equal(np.delete(m,atom,axis=0),np.delete(base,atom,axis=0))
                actual=to_cartesian(m)[atom]
                max_magnitude_error=max(max_magnitude_error,abs(np.linalg.norm(actual)-np.linalg.norm(vectors[atom])))
                max_chord_error=max(max_chord_error,abs(np.linalg.norm(actual-vectors[atom])-chord))
                records.append(dict(state_id=f'{sid}__wide-a{atom}-az{int(az)}-s{str(multiplier).replace(".","p")}-{sign:+d}',kind='tangent',atom=int(atom),azimuth_deg=az,multiplier=multiplier,sign=sign,absolute_step=chord,magmom=m))
    assert len(records)==219 and max_magnitude_error<1e-12 and max_chord_error<1e-12
    # Labels/geometry come from retained validation data. Only state IDs and
    # the selected magnetic direction differ; compression changes no values.
    stored=read(Path('/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/NiBr2/inputs')/sid/'manifest.json')
    moments=np.load(Path('/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/float64-moments')/f'{sid}.npy')
    for i,r in enumerate(records):
        assert np.max(abs(r['magmom']-moments[i]))<1e-12
        r.update({k:v for k,v in stored['records'][i].items() if k!='magmom_sha256'})
        r['magmom']=moments[i]
    byte_arrays={f:npy_bytes(v) for f,v in arrays.items() if f not in ['structure_id','magmom']}
    with zipfile.ZipFile(graph,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,payload in metadata.items():z.writestr(name,payload)
        z.writestr('__num_graphs__.npy',npy_bytes(np.array(len(records),dtype=np.int64)))
        for i,r in enumerate(records):
            for f in fields:
                payload = npy_bytes(np.array(r['state_id'])) if f=='structure_id' else npy_bytes(r['magmom']) if f=='magmom' else byte_arrays[f]
                z.writestr(f'{i}:{f}.npy',payload)
        z.writestr('__info__:node_num_list.npy',npy_bytes(np.full(len(records),len(arrays['x']),dtype=np.int64)))
        z.writestr('__info__:edge_num_list.npy',npy_bytes(np.full(len(records),arrays['edge_index'].shape[1],dtype=np.int64)))
        z.writestr('__info__:structure_num.npy',npy_bytes(np.array(len(records),dtype=np.int64)))
        z.writestr('__info__:all_structure_id.npy',npy_bytes(np.array([r['state_id'] for r in records])))
    for r in records:
        r['magmom_sha256']=digest(r.pop('magmom'))
    info=dict(structure_id=sid,source_graph_index=source_index,source_graph=str(source),graph=str(graph),source_array_hashes={f:digest(v) for f,v in arrays.items()},graph_sha256=sha(graph),records=records,magnetic_atoms=magnetic.tolist(),magnitude_error_max=max_magnitude_error,chord_error_max=max_chord_error)
    save(directory/'manifest.json',info)
    print('PREPARED',sid,graph.stat().st_size,flush=True)
    return info
