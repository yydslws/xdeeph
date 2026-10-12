"""Isolated CPU inference and scoring for the explicitly requested wide pilot."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
import csv, hashlib, itertools, json, shutil, subprocess, sys, tomllib, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path('/share/lws/projects/xdeeph')
C = ROOT/'control/dtr-seed-variance-20261010-v1'
OUT = ROOT/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.smoothness.inputs import graph_fields, npy, npy_bytes, digest, rotate
from evaluation.directional_benchmark_inputs import to_cartesian, from_cartesian, tangent_basis
from evaluation.smoothness.score import unpack, partitions, masked
from evaluation.smoothness.metrics import taylor_residual, frobenius, signal_to_noise

PROTOCOL = 'se-taylor-v1-fp64-x64in-wide'
SEEDS = [42,43,44]
DATA = 'CrI3-wide'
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
    graph = directory/'graph'/f'{DATA}.infer-HwithM.memory.npz'
    graph.parent.mkdir(parents=True,exist_ok=False)
    fields = graph_fields('HwithM')
    with zipfile.ZipFile(source) as z:
        arrays = {f:npy(z,f'{source_index}:{f}.npy') for f in fields}
        metadata = {i.filename:z.read(i) for i in z.infolist() if not i.filename.split(':',1)[0].isdigit() and not i.filename.startswith(('__num_graphs__','__info__:node_num_list','__info__:edge_num_list','__info__:structure_num','__info__:all_structure_id'))}
    assert str(arrays['structure_id'])==sid
    base = arrays['magmom'].astype(np.float64)
    vectors = to_cartesian(base)
    magnetic = np.flatnonzero((base[:,0]==1)&(base[:,1]>1e-12))
    assert len(magnetic)==8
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
    assert len(records)==195 and max_magnitude_error<1e-12 and max_chord_error<1e-12
    # Labels/geometry come from retained validation data. Only state IDs and
    # the selected magnetic direction differ; compression changes no values.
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

def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    base = ROOT/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160'
    old=read(base/'manifest.json')
    source=ROOT/'datasets/CrI3-graph/CrI3-mag.train-HwithM.memory.npz'
    splitpath=ROOT/'checkpoints/CrI3/capacity-scan-gaussian-n160/dataset_split.json'
    split=read(splitpath)
    # Uniform sample, selected before inspecting any wide residuals.
    selected=sorted(np.random.default_rng(20261010).choice(sorted(split['validate']),20,replace=False).tolist())
    assert len(set(selected))==20 and not(set(selected)&set(split['train']))
    with zipfile.ZipFile(source) as z:
        positions={str(v):i for i,v in enumerate(npy(z,'__info__:all_structure_id.npy'))}
    models={42:ROOT/'checkpoints/CrI3/capacity-scan-gaussian-n160/model'}
    for seed in [43,44]:
        models[seed]=ROOT/f'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/jobs/CrI3-G160-short-seed{seed}/runtime-model'
    protected={str(ROOT/'HANDOFF.md'):sha(ROOT/'HANDOFF.md'),str(splitpath):sha(splitpath),str(base/'manifest.json'):sha(base/'manifest.json'),str(base/'job/config.toml'):sha(base/'job/config.toml')}
    for seed,model in models.items():
        cfg=tomllib.loads((model/'train.toml').read_text())
        assert cfg['data']['dataloader']['batch_size']==1
        # Validate the same retained split for all seeds.
        seed_split=splitpath if seed==42 else Path(read(ROOT/f'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/jobs/CrI3-G160-short-seed{seed}/model-provenance.json')['source_model']).parent/'dataset_split.json'
        ss=read(seed_split)
        assert set(ss['validate'])==set(split['validate'])
        protected[str(seed_split)]=sha(seed_split)
        for p in model.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    save(OUT/'protected-sources.json',protected)
    items=[(sid,positions[sid],old['sigma_m'],source,selected) for sid in selected]
    with ThreadPoolExecutor(max_workers=4) as pool:
        infos=list(pool.map(build_graph,items))
    cache=OUT/'shared-new-jax-cache'
    warm=ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/jobs/CrI3-G160-short-seed43/DTR/job/inputs/.jax_jit_cache'
    shutil.copytree(warm,cache,copy_function=shutil.copy2)
    jobs=[]
    for seed,info in itertools.product(SEEDS,infos):
        sid=info['structure_id'];job=OUT/'jobs'/f'seed{seed}'/sid
        inputs=job/'inputs';inputs.mkdir(parents=True)
        (inputs/'graph').symlink_to(Path(info['graph']).parent,target_is_directory=True)
        (inputs/'.jax_jit_cache').symlink_to(cache,target_is_directory=True)
        template=(base/'job/config.toml').read_text();cfg=tomllib.loads(template)
        epochdirs=list((models[seed]/'params/best.pytree').glob('epoch_*'));assert len(epochdirs)==1
        epoch=int(epochdirs[0].name.split('_')[1])
        replacements=[(cfg['data']['inputs_dir'],str(inputs)),(cfg['data']['outputs_dir'],str(job/'outputs')),(cfg['model']['model_dir'],str(models[seed])),('device = "gpu*1"','device = "cpu"'),(f'load_model_epoch = {cfg["model"]["load_model_epoch"]}',f'load_model_epoch = {epoch}'),('dataset_name = "CrI3-x64in"',f'dataset_name = "{DATA}"'),('random_seed = 42',f'random_seed = {seed}')]
        for a,b in replacements:template=template.replace(a,b)
        config=job/'config.toml';config.write_text(template)
        cfg=tomllib.loads(template)
        assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1
        jobs.append(dict(seed=seed,structure_id=sid,directory=str(job),manifest=str(Path(info['graph']).parent.parent/'manifest.json'),config=str(config)))
    save(OUT/'job-plan.json',jobs)
    protocol=dict(protocol_id=PROTOCOL,CPU_only=True,models='CrI3 G160 short seed42/43/44, retained best checkpoint, bs=1 training',selection='uniform without replacement from sorted original validation IDs; RNG20261010; shared sample across seeds; no result-based selection',structures=selected,structure_count=20,magnetic_atoms_per_structure=8,azimuths_deg=AZIMUTHS,step_multipliers=STEPS,sigma_m=old['sigma_m'],states_per_structure=195,total_inference_states=11700,total_direction_residuals_per_model=640,input_precision='float64 spherical storage and trigonometry; unchanged moment magnitudes/other atoms/geometry/labels',local_residual='unchanged full-canonical fixed-H(0) cubic fit to six signed chord samples; Frobenius residual/response+1e-12',primary_metric='exp(mean(log(residual))); equal structures, equal active magnetic atoms, equal four tangent directions; no MAE gate',secondary_metric='arithmetic mean of same 640 scores for comparability',zero_repeats='3 per structure; shared baseline across every atom and direction; SNR<10 reported without filtering',bootstrap='2000 paired structure-cluster resamples, 20 clusters with replacement, all atoms/directions retained within each cluster; percentiles in log space',precision_floor='report zero scores if any; no arbitrary floor; if a score is exactly zero logarithmic metric is zero and log CI requires explicit treatment',retained_source_cache=str(source),cache_policy='copy retained CPU compiled cache to new task directory; only new cache is writable',pilot_success='max/min seed geometric DTR <=1.5, descriptive three-seed assessment; paired CI also reported',interpretation='geometric aggregation and expanded sampling both differ from baseline; compare eight-score geometric aggregation separately to avoid attributing all change to larger sampling')
    save(OUT/'protocol.json',protocol)
    print('PREPARATION COMPLETE',len(jobs),flush=True)

def run_task(task_index):
    entry=read(OUT/'job-plan.json')[task_index]
    job=Path(entry['directory']);info=read(entry['manifest'])
    env=os.environ.copy()
    env.update(JAX_COMPILATION_CACHE_DIR=str(OUT/'shared-new-jax-cache'),PYTHONPATH=str(ROOT/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(ROOT/'code'))
    cmd=['/share/lws/environments/deeph-xlafix/bin/python',str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',entry['config'],'--receipt',str(job/'runtime.json')]
    with (job/'inference.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    runtime=read(job/'runtime.json')
    assert runtime['jax_enable_x64'] and all('cpu' in v.lower() for v in runtime['devices'])
    predictions={p.parent.name:p for p in (job/'outputs').rglob('hamiltonian_pred.h5')}
    records=info['records'];assert len(predictions)==len(records)
    with zipfile.ZipFile(info['graph']) as z:
        edge_index=npy(z,'0:edge_index.npy');edge_attr=npy(z,'0:edge_attr.npy');edge_key=npy(z,'0:edge_key.npy');shape=npy(z,'0:shape_mask.npy');valid=shape&npy(z,'0:mask.npy')
    canonical=partitions(edge_index,edge_attr,edge_key)['full_canonical']
    def load(r):
        path=predictions[r['state_id']]
        value=unpack(path,shape,edge_key)
        assert value.dtype==np.dtype('complex128') and np.all(np.isfinite(value))
        return masked(value,valid,canonical)
    zeros=[load(r) for r in records if r['kind']=='zero'];center=zeros[0]
    noise=max(frobenius(v-center) for v in zeros[1:])
    rr=[]
    for atom,az in itertools.product(info['magnetic_atoms'],AZIMUTHS):
        selected=[r for r in records if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az]
        assert len(selected)==6
        scores=taylor_residual(center,np.stack([load(r) for r in selected]),np.array([r['sign']*r['absolute_step'] for r in selected]))
        se,res,response=scores;snr=signal_to_noise(response,noise,6)
        assert se>0 and np.isfinite(se)
        rr.append(dict(seed=entry['seed'],structure_id=entry['structure_id'],atom=atom,azimuth_deg=az,residual=se,residual_norm=res,response_norm=response,zero_noise_norm=noise,SNR=snr,reliable=bool(snr>=10)))
    assert len(rr)==32
    write(job/'direction-residuals.csv',rr)
    save(job/'completion.json',dict(done=True,seed=entry['seed'],structure=entry['structure_id'],directions=len(rr),runtime=runtime,unreliable=sum(not r['reliable'] for r in rr),minimum_residual=min(r['residual'] for r in rr)))
    print('TASK COMPLETE',task_index,entry['seed'],entry['structure_id'],flush=True)

def aggregate():
    protocol=read(OUT/'protocol.json');jobs=read(OUT/'job-plan.json')
    rows=[]
    for j in jobs:
        job=Path(j['directory']);assert read(job/'completion.json')['done']
        rows.extend(csv.DictReader((job/'direction-residuals.csv').open()))
    byseed=[];rng=np.random.default_rng(20261010);idx=rng.integers(0,20,(2000,20));boots=[]
    baseline=list(csv.DictReader((OUT.parent/'source-direction-residuals.csv').open()))
    for seed in SEEDS:
        rr=sorted([r for r in rows if int(r['seed'])==seed],key=lambda r:(r['structure_id'],int(r['atom']),float(r['azimuth_deg'])))
        x=np.array([float(r['residual']) for r in rr]).reshape(20,8,4);assert np.all(x>0)
        logboot=np.log(x).mean((1,2))[idx].mean(1);boots.append(logboot)
        lo,hi=np.exp(np.quantile(logboot,[.025,.975]))
        b=np.array([float(r['residual']) for r in baseline if r['model']==f'CrI3-G160-short-seed{seed}'])
        assert len(b)==8
        byseed.append(dict(seed=seed,structures=20,direction_scores=640,geometric_DTR=float(np.exp(np.log(x).mean())),arithmetic_DTR=float(x.mean()),CI95_low=float(lo),CI95_high=float(hi),CI_width_factor=float(hi/lo),baseline_eight_score_geometric_DTR=float(np.exp(np.log(b).mean())),baseline_eight_score_arithmetic_DTR=float(b.mean()),unreliable=sum(r['reliable']=='False' for r in rr)))
    pairs=[]
    for a,b in itertools.combinations(range(3),2):
        lo,hi=np.exp(np.quantile(boots[a]-boots[b],[.025,.975]))
        pairs.append(dict(seed_a=SEEDS[a],seed_b=SEEDS[b],ratio=byseed[a]['geometric_DTR']/byseed[b]['geometric_DTR'],CI95_low=float(lo),CI95_high=float(hi)))
    protected=read(OUT/'protected-sources.json');assert all(sha(p)==h for p,h in protected.items())
    # Re-read exactly the source records consumed by this pilot; avoid a broad scan.
    with zipfile.ZipFile(protocol['retained_source_cache']) as z:
        for sid in protocol['structures']:
            m=read(OUT/'inputs'/sid/'manifest.json')
            assert all(digest(npy(z,f'{m["source_graph_index"]}:{field}.npy'))==h for field,h in m['source_array_hashes'].items())
    write(OUT/'all-direction-residuals.csv',rows);write(OUT/'seed-summary.csv',byseed);write(OUT/'paired-seed-ratios.csv',pairs)
    d=np.array([r['geometric_DTR'] for r in byseed]);original=np.array([r['baseline_eight_score_arithmetic_DTR'] for r in byseed]);basegeom=np.array([r['baseline_eight_score_geometric_DTR'] for r in byseed])
    result=dict(done=True,protocol_id=PROTOCOL,CPU_only=True,old_results_and_HANDOFF_unchanged=True,models=3,residuals_per_model=640,wide_seed_max_min_factor=float(d.max()/d.min()),pilot_within_1p5=bool(d.max()/d.min()<=1.5),baseline_arithmetic_seed_factor=float(original.max()/original.min()),baseline_eight_direction_geometric_seed_factor=float(basegeom.max()/basegeom.min()),seed_geometric_mean_DTR=float(np.exp(np.log(d).mean())),seed_range=[float(d.min()),float(d.max())],total_unreliable=sum(r['unreliable'] for r in byseed))
    save(OUT/'completion.json',result)
    print(json.dumps(dict(result=result,seeds=byseed,pairs=pairs),indent=2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='task':run_task(int(sys.argv[2]))
    elif sys.argv[1]=='aggregate':aggregate()
    else:raise ValueError(sys.argv[1])
