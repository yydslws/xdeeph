"""Shared-input wide evaluation; retained artifacts are read-only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
import csv, hashlib, importlib.util, itertools, json, shutil, subprocess, sys, tempfile, tomllib, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path('/share/lws/projects/xdeeph')
C=ROOT/'control/se-taylor-wide-v1'
OUT=ROOT/'results/summaries/se-taylor-wide-v1'
PILOT=ROOT/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot'
spec=importlib.util.spec_from_file_location('wide_pilot',ROOT/'control/dtr-seed-variance-20261010-v1/wide.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
read,sha,save,write=w.read,w.sha,w.save,w.write
def rows(p):return list(csv.DictReader(Path(p).open()))
def protect(p,hashes):
    p=Path(p);hashes[str(p)]=sha(p)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'tasks.json').exists()
    protocol=read(PILOT/'protocol.json');sids=protocol['structures']
    models=[];jobs=[];protected={}
    protect(ROOT/'HANDOFF.md',protected)
    for r in rows(ROOT/'results/summaries/se-taylor-v1-fp64-x64in/models.csv'):
        retained=ROOT/'results/CrI3/se-taylor-v1-fp64-x64in'/r['run']
        runtime_model=Path(read(retained/'manifest.json')['runtime_model'])
        models.append(dict(id=f'CrI3-{r["model"]}-{r["stage"]}-seed42',basis=r['model'],stage=r['stage'],seed=42,model=str(runtime_model),old=str(retained/'metrics-detail.csv'),split=str(runtime_model.parent/'dataset_split.json')))
    for basis,stage,seed in itertools.product(['G128','G160'],['short','long'],[43,44]):
        mid=f'CrI3-{basis}-{stage}-seed{seed}'
        source=ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/jobs'/mid
        provenance=read(source/'model-provenance.json')
        models.append(dict(id=mid,basis=basis,stage=stage,seed=seed,model=str(source/'runtime-model'),old=str(source/'DTR/metrics-detail.csv'),split=str(Path(provenance['source_model']).parent/'dataset_split.json')))
    reference=set(read(models[0]['split'])['validate'])
    for m in models:
        assert set(read(m['split'])['validate'])==reference and set(sids)<=reference
        protect(m['split'],protected);protect(m['old'],protected)
        model=Path(m['model']);cfg=tomllib.loads((model/'train.toml').read_text())
        assert cfg['data']['dataloader']['batch_size']==1
        for p in [model/'train.toml',model/'variables.json',*(model/'params/best.pytree').rglob('*')]:
            if p.is_file():protect(p,protected)
        epochdirs=list((model/'params/best.pytree').glob('epoch_*'));assert len(epochdirs)==1
        m['epoch']=int(epochdirs[0].name.split('_')[1])
        m['reuse_pilot']=m['basis']=='G160' and m['stage']=='short'
        for sid in sids:
            manifest=PILOT/'inputs'/sid/'manifest.json';protect(manifest,protected)
            info=read(manifest)
            assert len(info['magnetic_atoms'])==8 and len(info['records'])==195
            if m['reuse_pilot']:
                job=PILOT/'jobs'/f'seed{m["seed"]}'/sid
                assert read(job/'completion.json')['done']
                for name in ['runtime.json','direction-residuals.csv','completion.json','config.toml']:protect(job/name,protected)
            else:
                job=OUT/'jobs'/m['id']/sid;job.mkdir(parents=True,exist_ok=True)
            jobs.append(dict(model=m['id'],seed=m['seed'],structure_id=sid,directory=str(job),manifest=str(manifest),reuse=m['reuse_pilot']))
    cache=OUT/'new-jax-cache';shutil.copytree(PILOT/'shared-new-jax-cache',cache)
    save(OUT/'models-plan.json',models);save(OUT/'all-jobs.json',jobs)
    save(OUT/'tasks.json',[j for j in jobs if not j['reuse']])
    save(OUT/'protected-sources.json',protected)
    save(OUT/'protocol.json',dict(protocol_id='se-taylor-wide-v1',structures=sids,models=20,new_tasks=sum(not j['reuse'] for j in jobs),reused_tasks=sum(j['reuse'] for j in jobs),bootstrap=2000,input_protocol=str(PILOT/'protocol.json'),method=str(ROOT/'methods/se-taylor-wide-v1/PROTOCOL.md')))
    print('PREPARED',len(models),len(jobs),'new',sum(not j['reuse'] for j in jobs),flush=True)

def task(index):
    entry=read(OUT/'tasks.json')[index];job=Path(entry['directory']);info=read(entry['manifest'])
    model=next(m for m in read(OUT/'models-plan.json') if m['id']==entry['model'])
    # Only this freshly allocated scratch directory is eligible for removal.
    scratch=Path(tempfile.mkdtemp(prefix=f'se-taylor-wide-v1-{os.getenv("SLURM_JOB_ID","local")}-',dir='/tmp'))
    assert shutil.disk_usage(scratch).free>8*1024**3
    inputs=scratch/'inputs';inputs.mkdir();(inputs/'graph').symlink_to(Path(info['graph']).parent,target_is_directory=True)
    (inputs/'.jax_jit_cache').symlink_to(OUT/'new-jax-cache',target_is_directory=True)
    base=ROOT/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'
    template=base.read_text();cfg=tomllib.loads(template)
    for a,b in [(cfg['data']['inputs_dir'],str(inputs)),(cfg['data']['outputs_dir'],str(scratch/'outputs')),(cfg['model']['model_dir'],model['model']),('device = "gpu*1"','device = "cpu"'),(f'load_model_epoch = {cfg["model"]["load_model_epoch"]}',f'load_model_epoch = {model["epoch"]}'),('dataset_name = "CrI3-x64in"','dataset_name = "CrI3-wide"'),('random_seed = 42',f'random_seed = {entry["seed"]}')]:template=template.replace(a,b)
    config=job/'config.toml'
    with config.open('x') as f:f.write(template)
    cfg=tomllib.loads(template)
    assert cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1
    env=os.environ.copy();env.update(JAX_COMPILATION_CACHE_DIR=str(OUT/'new-jax-cache'),PYTHONPATH=str(ROOT/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(ROOT/'code'),TMPDIR=str(scratch),TMP=str(scratch),TEMP=str(scratch),PYTHONPYCACHEPREFIX=str(scratch/'pycache'),XDG_CACHE_HOME=str(scratch/'cache'))
    cmd=['/share/lws/environments/deeph-xlafix/bin/python',str(C/'infer_compressed.py'),'infer','--config',str(config),'--receipt',str(job/'runtime.json')]
    with (job/'inference.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    runtime=read(job/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    preds={p.parent.name:p for p in (scratch/'outputs').rglob('hamiltonian_pred.h5')};assert len(preds)==195
    with zipfile.ZipFile(info['graph']) as z:
        ei,ea,ek,shape,mask=[w.npy(z,f'0:{f}.npy') for f in ['edge_index','edge_attr','edge_key','shape_mask','mask']]
        assert w.npy(z,'0:magmom.npy').dtype==np.float64
    canonical=w.partitions(ei,ea,ek)['full_canonical'];valid=shape&mask
    def load(r):
        v=w.unpack(preds[r['state_id']],shape,ek);assert v.dtype==np.complex128 and np.all(np.isfinite(v))
        return w.masked(v,valid,canonical)
    records=info['records'];zeros=[load(r) for r in records if r['kind']=='zero'];center=zeros[0]
    noise=max(w.frobenius(v-center) for v in zeros[1:]);rr=[]
    for atom,az in itertools.product(info['magnetic_atoms'],w.AZIMUTHS):
        selected=[r for r in records if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az]
        se,res,response=w.taylor_residual(center,np.stack([load(r) for r in selected]),np.array([r['sign']*r['absolute_step'] for r in selected]))
        snr=w.signal_to_noise(response,noise,6);assert se>0 and np.isfinite(se)
        rr.append(dict(model=entry['model'],seed=entry['seed'],structure_id=entry['structure_id'],atom=atom,azimuth_deg=az,residual=se,residual_norm=res,response_norm=response,zero_noise_norm=noise,SNR=snr,reliable=bool(snr>=10)))
    write(job/'direction-residuals.csv',rr)
    for p in (scratch/'outputs').glob('*/deepx.log'):shutil.copy2(p,job/'deepx.log')
    save(job/'completion.json',dict(done=True,directions=len(rr),model=entry['model'],structure=entry['structure_id'],input_manifest_sha256=sha(entry['manifest']),runtime=runtime,raw_outputs_reproducible=True,temporary_raw_outputs=str(scratch/'outputs'),raw_output_policy='node-local newly generated inference only; removed after successful scoring'))
    # No retained result, model, split or source graph is inside scratch.
    shutil.rmtree(scratch)
    print('DONE',index,entry['model'],entry['structure_id'],flush=True)

def aggregate():
    models=read(OUT/'models-plan.json');jobs=read(OUT/'all-jobs.json');sids=read(OUT/'protocol.json')['structures']
    allrows=[];summaries=[];logs={};old={};draws={}
    idx=np.random.default_rng(20261010).integers(0,20,(2000,20))
    for m in models:
        rr=[]
        for j in jobs:
            if j['model']!=m['id']:continue
            job=Path(j['directory']);assert read(job/'completion.json')['done']
            runtime=read(job/'runtime.json');assert runtime['jax_enable_x64']
            for r in rows(job/'direction-residuals.csv'):r['model']=m['id'];rr.append(r)
        rr.sort(key=lambda r:(sids.index(r['structure_id']),int(r['atom']),float(r['azimuth_deg'])))
        assert len(rr)==640 and len({(r['structure_id'],r['atom'],r['azimuth_deg']) for r in rr})==640
        x=np.array([float(r['residual']) for r in rr]).reshape(20,8,4);assert np.all(x>0)
        log=np.log(x).mean((1,2));logs[m['id']]=log;boot=log[idx].mean(1);draws[m['id']]=boot
        lo,hi=np.exp(np.quantile(boot,[.025,.975]))
        b=np.array([float(r['se']) for r in rows(m['old']) if r['partition']=='full_canonical' and r['direction'] in ['tangent_1','tangent_2']]);assert len(b)==8
        old[m['id']]=b
        summaries.append(dict(model=m['id'],basis=m['basis'],stage=m['stage'],seed=m['seed'],DTR=float(np.exp(log.mean())),CI95_low=lo,CI95_high=hi,arithmetic_DTR=float(x.mean()),old_DTR=float(b.mean()),old_geometric_DTR=float(np.exp(np.log(b).mean())),unreliable=sum(r['reliable'].lower()!='true' for r in rr)))
        allrows.extend(rr)
    def pair(a,b):
        ratio=float(np.exp(logs[a].mean()-logs[b].mean()));lo,hi=np.exp(np.quantile(draws[a]-draws[b],[.025,.975]))
        return dict(model_a=a,model_b=b,ratio_a_over_b=ratio,CI95_low=lo,CI95_high=hi,excludes_one=bool(lo>1 or hi<1),significant_over_1p5=bool((lo>1 and ratio>1.5) or (hi<1 and ratio<1/1.5)))
    pairs=[]
    for stage in ['short','long']:
        group=[m for m in models if m['stage']==stage]
        for a,b in itertools.combinations(group,2):pairs.append(dict(stage=stage,formal_seed42=a['seed']==b['seed']==42,**pair(a['id'],b['id'])))
    contrasts=[]
    for stage in ['short','long']:
        groups={family:[m['id'] for m in models if m['seed']==42 and m['stage']==stage and m['basis'].startswith(family)] for family in ['G','B']}
        delta=np.stack([logs[mid] for mid in groups['G']]).mean(0)-np.stack([logs[mid] for mid in groups['B']]).mean(0)
        lo,hi=np.exp(np.quantile(delta[idx].mean(1),[.025,.975]))
        cross=[pair(a,b) for a,b in itertools.product(groups['G'],groups['B'])]
        contrasts.append(dict(stage=stage,contrast='geometric mean of three Gaussian / geometric mean of three Bessel; seed42',ratio=float(np.exp(delta.mean())),CI95_low=lo,CI95_high=hi,G_smoother_pairs=sum(p['ratio_a_over_b']<1 for p in cross),G_significantly_over_1p5_smoother_pairs=sum(p['ratio_a_over_b']<1 and p['significant_over_1p5'] for p in cross),B_significantly_over_1p5_smoother_pairs=sum(p['ratio_a_over_b']>1 and p['significant_over_1p5'] for p in cross),cross_family_pairs=9))
    ratios=[]
    for short in [m for m in models if m['stage']=='short']:
        long=next(m for m in models if m['basis']==short['basis'] and m['seed']==short['seed'] and m['stage']=='long')
        a,b=long['id'],short['id']
        ratios.append(dict(basis=short['basis'],seed=short['seed'],**pair(a,b),old_arithmetic_long_over_short=float(old[a].mean()/old[b].mean()),old_geometric_long_over_short=float(np.exp(np.log(old[a]).mean()-np.log(old[b]).mean()))))
    rng=np.random.default_rng(20261011);splits=[rng.permutation(20) for _ in range(1000)]
    reliability=[];halfrows=[]
    panels={'all20':[m['id'] for m in models],'formal12':[m['id'] for m in models if m['seed']==42]}
    for stage in ['short','long']:
        panels[stage+'10']=[m['id'] for m in models if m['stage']==stage]
        panels[stage+'-formal6']=[m['id'] for m in models if m['stage']==stage and m['seed']==42]
    for name,ids in panels.items():
        X=np.stack([logs[mid] for mid in ids]);rhos=[]
        for perm in splits:rhos.append(float(spearmanr(X[:,perm[:10]].mean(1),X[:,perm[10:]].mean(1)).statistic))
        reliability.append(dict(panel=name,models=len(ids),fixed_split_spearman=rhos[0],random_split_median=float(np.median(rhos)),random_split_p025=float(np.quantile(rhos,.025)),random_split_p975=float(np.quantile(rhos,.975)),splits=1000))
    perm=splits[0]
    for m in models:halfrows.append(dict(model=m['id'],half_A_DTR=float(np.exp(logs[m['id']][perm[:10]].mean())),half_B_DTR=float(np.exp(logs[m['id']][perm[10:]].mean()))))
    protected=read(OUT/'protected-sources.json');assert all(sha(p)==h for p,h in protected.items())
    write(OUT/'models.csv',summaries);write(OUT/'directions.csv',allrows);write(OUT/'paired-comparisons.csv',pairs);write(OUT/'family-contrasts.csv',contrasts);write(OUT/'long-short.csv',ratios);write(OUT/'split-half.csv',reliability);write(OUT/'half-models.csv',halfrows)
    save(OUT/'split-structures.json',dict(half_A=[sids[i] for i in perm[:10]],half_B=[sids[i] for i in perm[10:]]))
    save(OUT/'completion.json',dict(done=True,models=len(models),scores=len(allrows),paired_within_budget_comparisons=len(pairs),bootstrap=2000,unreliable=sum(r['unreliable'] for r in summaries),protected_hashes_verified=len(protected),old_results_and_HANDOFF_unchanged=True))
    print('AGGREGATED',len(models),len(allrows),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='task':task(int(sys.argv[2]))
    elif sys.argv[1]=='aggregate':aggregate()
