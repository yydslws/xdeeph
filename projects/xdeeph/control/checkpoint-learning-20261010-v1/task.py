"""CPU checkpoint trajectories; retained sources are read only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sys, json, csv, re, zipfile, io, shutil, subprocess, tomllib, time, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py
from scipy import linalg
ROOT=Path('/share/lws/projects/xdeeph')
C=ROOT/'control/checkpoint-learning-20261010-v1'
OUT=ROOT/'results/summaries/checkpoint-learning-20261010-v1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'control/robust-implied-exchange-20261010-v1')]
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
from regression import regress, DELTA
from evaluation.directional_benchmark_inputs import read_npy, npy_bytes
from evaluation import physical_consistency as pc, a3_fp64 as a
from evaluation.smoothness import score

def read(p): return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def write(p,rr):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def sha(p): return a.file_sha256(Path(p))

def prepare():
    assert not (C/'plan.json').exists()
    jobs=read(ROOT/'control/reference-bootstrap-multicurve-20261009-v1/job-plan.json')
    ni=read(ROOT/'control/robust-implied-exchange-20261010-v1/plan.json')
    models=[]
    for material,basis in [('NiBr2',96),('CrI3',128),('CrI3',160)]:
        for seed in [43,44]:
            label=f'{material}-G{basis}-long-seed{seed}'
            j=next(j for j in (ni['models'] if material=='NiBr2' else jobs) if j['label']==(label.replace('NiBr2-','') if material=='NiBr2' else label))
            source=Path(j['source_model']);log=(source.parent/'deepx.log').read_text();assert 'Use-Best-Epoch' in log
            history={int(e):float(v) for e,v in re.findall(r'Epoch\s+(\d+).*?Val-Loss\s+([0-9.eE+-]+)',log)}
            split=source.parent/'dataset_split.json'
            if material=='NiBr2':
                graph=ni['models'][-1]['graph'];template=j['template'];cache=Path(j['directory'])/'inputs/.jax_jit_cache';manifest=None
            else:
                manifest=j['reference_manifest'];template=j['config_template'];cache=Path(j['directory'])/'DTR/job/inputs/.jax_jit_cache';graph=None
            models.append(dict(label=label,material=material,basis=basis,seed=seed,source=str(source),history=history,final_epoch=max(history),split=str(split),template=template,cache=str(cache),manifest=manifest,graph=graph))
    # Every run has the same original partition within its material.
    for material in ['CrI3','NiBr2']:
        mm=[m for m in models if m['material']==material];reference=read(mm[0]['split'])
        assert (len(reference['train']),len(reference['validate']))==((300,100) if material=='NiBr2' else (588,196))
        assert all(read(m['split'])==reference for m in mm)
    cr=models[2];m=read(cr['manifest']);source=ROOT/'datasets/CrI3-graph/CrI3-mag.train-HwithM.memory.npz'
    val=list(map(str,read(cr['split'])['validate'])); graph=OUT/'inputs/graph/CrI3-checkpoint-x64.infer-HwithM.memory.npz'
    graph.parent.mkdir(parents=True)
    with zipfile.ZipFile(source) as z:
        ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));ix={s:i for i,s in enumerate(ids)}
    from evaluation.smoothness.infer import slice_graph_cache
    vg=OUT/'inputs-validation/graph/CrI3-validation.infer-HwithM.memory.npz'
    slice_graph_cache(source,vg,[ix[s] for s in val],val)
    records=a.merge_graph(graph,[(Path(m['combined_graph']),[(i,r) for i,r in enumerate(m['combined_records'])]),(vg,[(i,dict(state_id=s)) for i,s in enumerate(val)])])
    q=graph.with_suffix('.x64.npz')
    with zipfile.ZipFile(graph) as z,zipfile.ZipFile(q,'w',compression=zipfile.ZIP_STORED) as dst:
        for info in z.infolist():
            data=npy_bytes(read_npy(z,info.filename).astype(np.float64)) if info.filename.endswith(':magmom.npy') else z.read(info.filename)
            dst.writestr(info.filename,data)
    q.replace(graph)
    for mm in models:
        if mm['material']=='CrI3':mm['graph']=str(graph)
    protected={str(ROOT/'HANDOFF.md'):sha(ROOT/'HANDOFF.md'),str(source):sha(source),str(vg):sha(vg)}
    points=[]
    for mm in models:
        for p in [mm['split'],mm['template'],mm['graph'],Path(mm['source'])/'train.toml',Path(mm['source']).parent/'deepx.log']:
            protected[str(p)]=sha(p)
        with zipfile.ZipFile(mm['graph']) as z:
            count=int(read_npy(z,'__num_graphs__.npy'));assert all(read_npy(z,f'{i}:magmom.npy').dtype==np.float64 for i in range(count))
        for mode in ['latest','best']:
            for ep in sorted((Path(mm['source'])/f'params/{mode}.pytree').glob('epoch_*'),key=lambda p:int(p.name[6:])):
                epoch=int(ep.name[6:]);meta=read(ep/'_CHECKPOINT_METADATA');assert meta['commit_timestamp_nsecs']
                assert epoch in mm['history']
                points.append(dict(**mm,mode=mode,epoch=epoch,logged_validation_mae=mm['history'][epoch],directory=str(OUT/'points'/f'{mm["label"]}-{mode}-e{epoch:04d}')))
    assert len(points)==66
    save(C/'plan.json',dict(models=models,points=points,Ni_split=ni['split'],Ni_graph=models[0]['graph'],Cr_validation=val,Cr_manifest=cr['manifest'],protected=protected,definition=dict(settings='CPU N3 fp64 batch_size=1 float64 magnetic input',MAE='complex modulus, all physical elements included by shape & loss masks; structure mean; logged training MAE separately retained',exchange='all300 Huber, pure direction cos shell13 and shell2 plus intercept, valence sorted bands109-288, J13=-beta13/27; validation100 descriptive fit also reported',attribution='DFT c†Sc=1 first-order error, valence109-288 and occupied1-288; shared total-error Huber weights yield additive block coefficients; Ni onsite combined, Br onsite, hopping',cross_material='epochs and fraction of own final epoch; descriptive temporal correspondence only')))
    print('Prepared',len(points),'checkpoints',flush=True)

def point(index):
    plan=read(C/'plan.json');p=plan['points'][index];dest=Path(p['directory']);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists():return
    model=dest/'model';model.mkdir(exist_ok=True);protected={}
    for n in ['train.toml','variables.json']:
        src=Path(p['source'])/n;protected[str(src)]=sha(src);shutil.copy2(src,model/n)
    for kind in ['params','states']:
        src=Path(p['source'])/kind/f'{p["mode"]}.pytree'/f'epoch_{p["epoch"]}'
        target=model/kind/f'{p["mode"]}.pytree'/src.name
        if not target.exists():shutil.copytree(src,target)
        for f in src.rglob('*'):
            if f.is_file():protected[str(f)]=sha(f);assert sha(target/f.relative_to(src))==protected[str(f)]
    text=(model/'train.toml').read_text()
    if p['material']=='NiBr2' and 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):
        (model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
    inputs=dest/'inputs';inputs.mkdir(exist_ok=True)
    if not (inputs/'graph').exists():(inputs/'graph').symlink_to(Path(p['graph']).parent,target_is_directory=True)
    if not (inputs/'.jax_jit_cache').exists():shutil.copytree(p['cache'],inputs/'.jax_jit_cache')
    import tomli_w
    cfg=tomllib.loads(Path(p['template']).read_text());cfg['system'].update(device='cpu',float_type='fp64',random_seed=p['seed'])
    cfg['data'].update(inputs_dir=str(inputs),outputs_dir=str(dest/'outputs'))
    cfg['data']['graph']['dataset_name']=Path(p['graph']).name.split('.infer-')[0]
    cfg['data']['dataloader']['batch_size']=1
    cfg['model'].update(model_dir=str(model),load_model_type=p['mode'],load_model_epoch=p['epoch'],diffusion_iterations=2)
    cfg['process']['infer'].update(target_symmetrize=True,standardize_gauge=False)
    config=dest/'config.toml';config.write_text(tomli_w.dumps(cfg))
    env={**os.environ,'JAX_COMPILATION_CACHE_DIR':str(inputs/'.jax_jit_cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':'1099511627776'}
    with (dest/'inference.log').open('a') as f:
        subprocess.run(['/share/lws/environments/deeph-xlafix/bin/python',str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',str(config),'--receipt',str(dest/'runtime.json')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    runtime=read(dest/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in x.lower() for x in runtime['devices'])
    result={k:p[k] for k in ['label','material','basis','seed','epoch','mode','final_epoch','logged_validation_mae']}
    if p['material']=='CrI3':
        m=read(p['manifest']);idx=a.output_index(dest,[r['state_id'] for r in m['combined_records']]+plan['Cr_validation'])
        zero={r['state_id']:idx[r['state_id']] for r in m['profiles']['zero']['records']};perturb={r['state_id']:idx[r['state_id']] for r in m['profiles']['perturbations']['records']};details=[]
        for s in m['structures']:details+=score.score_structure(dest,m,p['label'],s['structure_id'],zero,perturb)['details']
        selected=[r for r in details if r['partition']=='full_canonical' and r['direction'] in ['tangent_1','tangent_2']];assert len(selected)==8
        result['DTR']=float(np.mean([float(r['se']) for r in selected]));write(dest/'DTR-details.csv',details)
        mae=cr_mae(p,plan,idx)
        result['validation_mae']=float(np.mean([r['MAE'] for r in mae]));write(dest/'validation-MAE.csv',mae)
    assert all(sha(k)==h for k,h in protected.items())
    save(dest/'source-integrity.json',dict(CPU_only=True,source_hashes=protected,unchanged=True))
    save(dest/'summary.json',result);print('DONE',result,flush=True)

def cr_mae(p,plan,idx):
    mae=[]
    with zipfile.ZipFile(p['graph']) as z:
        ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));ix={s:i for i,s in enumerate(ids)}
        mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(read_npy(z,'__info__:common_orbital_num.npy'))
        for sid in plan['Cr_validation']:
            i=ix[sid];shape=read_npy(z,f'{i}:shape_mask.npy');mask=read_npy(z,f'{i}:mask.npy');keys=read_npy(z,f'{i}:edge_key.npy')
            counts=np.array([sum(2*int(l)+1 for l in mapping[int(atom)]) for atom in read_npy(z,f'{i}:x.npy')])
            pred=np.concatenate([b.ravel() for b in pc.read_hdf5_blocks(idx[sid],keys,counts)])
            label=np.concatenate([b.ravel() for b in pc.decode_graph_labels(read_npy(z,f'{i}:label.npy'),shape,keys,counts,common)])
            valid=np.concatenate([b.ravel().real.astype(bool) for b in pc.decode_graph_labels((shape&mask).astype(np.complex128),shape,keys,counts,common)])
            delta=(pred-label)[valid]
            mae.append(dict(structure_id=sid,MAE=float(np.mean(abs(delta))),MAE_real_imag=float(np.mean(abs(delta.real)+abs(delta.imag))/2),n=len(delta)))
    return mae

def fix_pilot_mae(indices=(22,23,24)):
    plan=read(C/'plan.json')
    for index in indices:
        p=plan['points'][index];dest=Path(p['directory']);summary=read(dest/'summary.json')
        m=read(p['manifest']);idx=a.output_index(dest,[r['state_id'] for r in m['combined_records']]+plan['Cr_validation'])
        mae=cr_mae(p,plan,idx);summary['validation_mae']=float(np.mean([r['MAE'] for r in mae]));write(dest/'validation-MAE.csv',mae);save(dest/'summary.json',summary)
        print('Correct physical orbital ordering checked for initial Cr checkpoint MAE',summary,flush=True)

G=None
def init_spectra():
    global G
    plan=read(C/'plan.json');points=[p for p in plan['points'] if p['material']=='NiBr2'];graph=plan['Ni_graph'];z=zipfile.ZipFile(graph)
    ae=load_module('trajectory_energy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py')
    g=ae.geometry(graph);keys,counts,lat,sk=g[:4];common=g[5];ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')))
    perm=[];tags=[];bounds=[0];slices=[];off=np.r_[0,np.cumsum(2*counts)];atoms=read_npy(z,'0:x.npy')
    for e,k in enumerate(keys):
        aa,bb=k[3:];na,nb=counts[aa],counts[bb]
        perm.append((e*4*common**2+np.arange(4*common**2).reshape(2,2,common,common)[:,:,:na,:nb].transpose(0,2,1,3)).ravel())
        onsite=np.all(k[:3]==0) and aa==bb;tag=0 if onsite and atoms[aa]==28 else 1 if onsite else 2
        tags.extend([tag]*(4*na*nb));bounds.append(bounds[-1]+4*na*nb);slices.append((slice(off[aa],off[aa+1]),slice(off[bb],off[bb+1])))
    indices=[];all_indices=read(C/'Ni-prediction-index.json') if (C/'Ni-prediction-index.json').exists() else None
    for p in points:
        assert read(Path(p['directory'])/'source-integrity.json')['unchanged']
        indices.append({s:Path(path) for s,path in all_indices[p['directory']].items()} if all_indices and p['directory'] in all_indices else a.output_index(Path(p['directory']),ids))
    G=dict(plan=plan,points=points,z=z,g=g,ids=ids,ae=ae,perm=np.concatenate(perm),tags=np.array(tags),bounds=np.array(bounds),slices=slices,phases=np.exp(2j*np.pi*ae.POINTS@keys[:,:3].T),indices=indices)

def spectrum_one(i):
    g=G;sid=g['ids'][i];dest=OUT/'structures'/f'{sid}.npz'
    if dest.exists():return sid
    label=read_npy(g['z'],f'{i}:label.npy');shape=read_npy(g['z'],f'{i}:shape_mask.npy');mask=read_npy(g['z'],f'{i}:mask.npy')
    for field,ref in [('edge_key',g['g'][0]),('shape_mask',g['g'][6]),('lattice',g['g'][2]),('overlap',read_npy(g['z'],'0:overlap.npy'))]:assert np.array_equal(read_npy(g['z'],f'{i}:{field}.npy'),ref)
    dft=label.ravel()[g['perm']].astype(np.complex128);valid=(shape&mask).ravel()[g['perm']]
    hb=pc.decode_graph_labels(label,shape,g['g'][0],g['g'][1],g['g'][5]);hk,_,_=pc.assemble_bloch(hb,*g['g'][:3],g['ae'].POINTS)
    sens=np.zeros((2,len(dft)),np.complex128);dftev=[];quality=[];direct=np.zeros(2)
    if i==0:
        phb=pc.read_hdf5_blocks(g['indices'][0][sid],g['g'][0],g['g'][1]);dh,_,_=pc.assemble_bloch([pp-dd for pp,dd in zip(phb,hb)],*g['g'][:3],g['ae'].POINTS)
    for k,(h,s) in enumerate(zip(hk,g['g'][3])):
        ev,c=linalg.eigh((h+h.conj().T)/2,(s+s.conj().T)/2,subset_by_index=[0,287],driver='gvx',check_finite=False);dftev.append(ev)
        if k==0:
            orth=float(abs(c.conj().T@s@c-np.eye(288)).max());assert orth<1e-8;quality.append(orth)
        for segment,cc in enumerate([c,c[:,108:288]]):
            if i==0:direct[segment]+=float(np.trace(cc.conj().T@dh[k]@cc).real)/16
            density=cc@cc.conj().T
            for e,(rr,cols) in enumerate(g['slices']):sens[segment,g['bounds'][e]:g['bounds'][e+1]]+=g['phases'][k,e]*density[cols,rr].T.ravel()/16
    spectra=[];components=[];maes=[];hashes=[]
    for p,ix in zip(g['points'],g['indices']):
        path=ix[sid]
        with h5py.File(path) as f:
            pred=f['entries'][:];assert pred.dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],g['g'][0]);assert np.array_equal(f['chunk_boundaries'][:],g['bounds'])
        delta=pred-dft;maes.append([float(abs(delta[valid]).mean()),float((abs(delta[valid].real)+abs(delta[valid].imag)).mean()/2)])
        v,q=g['ae'].eigens(pc.read_hdf5_blocks(path,g['g'][0],g['g'][1]),g['g'],verify=i==0);spectra.append(v)
        product=sens*delta;assert abs(product.sum(1).imag).max()<1e-8
        parts=np.array([np.bincount(g['tags'],weights=pp.real,minlength=3) for pp in product]);assert np.allclose(parts.sum(1),product.sum(1).real,rtol=0,atol=1e-9)
        if i==0 and len(spectra)==1:assert np.allclose(parts.sum(1),direct,rtol=0,atol=1e-8),(parts.sum(1),direct)
        components.append(parts);hashes.append(sha(path))
    np.savez_compressed(dest,structure_id=sid,prediction=np.array(spectra),dft_occupied=np.array(dftev),first_order=np.array(components),MAE=np.array(maes),source_hashes=np.array(hashes),S_orthogonality=quality,k_fractional=g['ae'].POINTS)
    print('SPECTRUM',i,sid,flush=True);return sid

def spectra(chunk):
    (OUT/'structures').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8,initializer=init_spectra) as pool:list(pool.map(spectrum_one,range(chunk*8,min((chunk+1)*8,400))))

def index_ni():
    plan=read(C/'plan.json')
    with zipfile.ZipFile(plan['Ni_graph']) as z:ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')))
    indices={}
    for p in plan['points']:
        if p['material']=='NiBr2':
            assert read(Path(p['directory'])/'source-integrity.json')['unchanged']
            indices[p['directory']]={s:str(path) for s,path in a.output_index(Path(p['directory']),ids).items()}
    save(C/'Ni-prediction-index.json',indices);print('Prediction paths bound',sum(len(v) for v in indices.values()),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='point':point(int(sys.argv[2]))
    elif sys.argv[1]=='spectra':spectra(int(sys.argv[2]))
    elif sys.argv[1]=='fix-pilot-mae':fix_pilot_mae([int(i) for i in sys.argv[2:]] or [22,23,24])
    elif sys.argv[1]=='index-ni':index_ni()
