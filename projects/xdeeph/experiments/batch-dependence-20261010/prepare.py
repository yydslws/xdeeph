from pathlib import Path
import sys, json, io, zipfile, tomllib, copy, subprocess
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph'); OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.fp64_noise_validation import merge_graph
from evaluation.smoothness.infer import config_text
from common.paths import file_sha256

def save(p,v): p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')

def main():
    assert not (OUT/'manifest.json').exists()
    source=ROOT/'code/CrI3/graph/CrI3-mag.train-HwithM.memory.npz'
    with np.load(source,allow_pickle=True) as z:
        ids=[str(x) for x in z['__info__:all_structure_id']]
    selected={sid:ids.index(sid) for sid in ['84_4','32_6','20_7']}
    models={'A':'capacity-scan-gaussian-n160-long','B':'batch-4'}
    protected={str(ROOT/'HANDOFF.md'):file_sha256(ROOT/'HANDOFF.md'),str(source):file_sha256(source)}
    for run in models.values():
        base=ROOT/'checkpoints/CrI3'/run
        for p in base.rglob('*'):
            if p.is_file(): protected[str(p)]=file_sha256(p)
        split=json.loads((base/'dataset_split.json').read_text())
        assert all(s in split['validate'] for s in selected)
    profiles={}; jobs=[]
    definitions=[(f'n{n}',['84_4']*n,'original','T1') for n in [1,2,3,4,5,6,8]]
    definitions += [('pair-32',['84_4','32_6'],'original','T2'),('pair-20',['84_4','20_7'],'original','T2'),('reverse-32',['32_6','84_4'],'original','T2')]
    definitions += [(f'{mode}-{n}',['84_4']*n,mode,'T4') for mode in ['zero','parallel-z'] for n in [1,2]]
    for name,sids,mode,task in definitions:
        dataset='CrI3-batch-dependence-'+name
        graph=OUT/'inputs'/name/'graph'/f'{dataset}.infer-HwithM.memory.npz'
        rows=[{'state_id':f'pos{i:02d}__{sid}','source_id':sid,'source_index':selected[sid]} for i,sid in enumerate(sids)]
        if mode=='original': merge_graph(graph,[(source,[(r['source_index'],r) for r in rows])])
        else:
            graph.parent.mkdir(parents=True,exist_ok=True)
            original=OUT/'inputs'/name/'original.memory.npz'
            merge_graph(original,[(source,[(r['source_index'],r) for r in rows])])
            with zipfile.ZipFile(original) as z,zipfile.ZipFile(graph,'w',compression=zipfile.ZIP_STORED) as out:
                for key in z.namelist():
                    payload=z.read(key)
                    if key.endswith(':magmom.npy'):
                        m=np.load(io.BytesIO(payload),allow_pickle=False).astype(np.float64)
                        if mode=='zero': m[:,1:]=0
                        else: m[:,2:]=0
                        b=io.BytesIO();np.save(b,m);payload=b.getvalue()
                    out.writestr(key,payload)
        profiles[name]={'graph':str(graph),'dataset':dataset,'records':rows,'mode':mode,'sha256':file_sha256(graph)}
        for model,run in models.items():
            if task=='T4' and model=='B': continue
            jobname=f'{model}-{name}';d=OUT/'jobs'/jobname;d.mkdir(parents=True)
            text=config_text('CrI3',run,name,d/'outputs',ROOT/'checkpoints/CrI3'/run/'model',inputs_dir=graph.parent.parent,dataset=dataset)
            text=text.replace('float_type = "fp32"','float_type = "fp64"').replace('batch_size = 1',f'batch_size = {len(sids)}')
            (d/'config.toml').write_text(text)
            jobs.append({'name':jobname,'task':task,'model':model,'run':run,'profile':name,'batch_size':len(sids),'directory':str(d)})
    # A training graph view for initialization only; original split is kept.
    t6input=OUT/'inputs'/'resume'/'graph';t6input.mkdir(parents=True)
    (t6input/source.name).symlink_to(source)
    import tomli_w
    raw=tomllib.loads((ROOT/'checkpoints/CrI3/batch-4/model/train.toml').read_text())
    def clean(v):
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items() if not k.startswith('_')}
        return v
    base=clean(raw)
    base['data']['inputs_dir']=str(t6input.parent)
    base['data']['split']['dataset_split_json']=str(ROOT/'checkpoints/CrI3/batch-4')
    base['data']['graph']['parallel_num']=1
    base['data']['graph']['disk_shards_indices']=[]
    base['data']['graph']['common_orbital_types']=''
    base['model']['advanced']['bs3b_orbital_types']=''
    base['data']['dataloader'].update(async_loading=False,num_workers=0,buffer_size=0)
    base['process']['train']['max_epoch']=0
    base['process']['train']['continued'].update(enable=True,new_training_data=False,new_optimizer=False,previous_output_dir=str(ROOT/'checkpoints/CrI3/batch-4'),load_model_type='best',load_model_epoch=293)
    t6=[]
    for key,value in [('batch_size',1),('float_type','fp64'),('sampler_type','by_edge'),('edge_budget',4096)]:
        cfg=copy.deepcopy(base);d=OUT/'T6'/key;d.mkdir(parents=True)
        cfg['data']['outputs_dir']=str(d/'outputs')
        cfg['system' if key=='float_type' else 'data']['float_type' if key=='float_type' else 'dataloader'] = value if key=='float_type' else {**cfg['data']['dataloader'],key:value}
        (d/'config.toml').write_text(tomli_w.dumps(cfg))
        t6.append({'key':key,'requested':value,'directory':str(d)})
    manifest={'models':models,'source_graph':str(source),'selected':selected,'profiles':profiles,'jobs':jobs,'T6':t6,'protected_sha256':protected}
    save(OUT/'manifest.json',manifest)
    save(OUT/'progress.json',{'prepared':True,'T1':'pending','T2':'pending','T3':'pending','T4':'pending','T5':'pending','T6':'pending'})
    # Separate GPU allocations allow independent shape compilations.
    groups={f'T1-n{n}':[j['name'] for j in jobs if j['profile']==f'n{n}'] for n in [1,2,3,4,5,6,8]}
    groups['T2']=[j['name'] for j in jobs if j['task']=='T2']
    groups['T4']=[j['name'] for j in jobs if j['task']=='T4']
    groups['T6']=['T6']
    save(OUT/'groups.json',groups)
    for group,names in groups.items():
        script=f'''#!/bin/bash
#SBATCH --job-name=bd-{group}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output={OUT}/{group}-%j.out
#SBATCH --error={OUT}/{group}-%j.err
set -euo pipefail
export TMPDIR={OUT}/tmp/{group}
export XDG_CACHE_HOME=$TMPDIR/cache PYTHONPYCACHEPREFIX=$TMPDIR/pycache MPLCONFIGDIR=$TMPDIR/matplotlib
export JAX_COMPILATION_CACHE_DIR={OUT}/jax-cache
export JAX_ENABLE_COMPILATION_CACHE=true JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH={ROOT}/tmp/smoke-g128-xlafix-20261005/runtime:{ROOT}/code
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python {OUT}/run_group.py {group}
'''
        (OUT/f'submit-{group}.sh').write_text(script)
    print(json.dumps({'jobs':len(jobs),'groups':len(groups),'selected':selected}))
if __name__=='__main__':main()
