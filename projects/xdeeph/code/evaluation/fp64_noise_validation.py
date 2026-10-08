#!/usr/bin/env python3
"""Isolated N3 full-circle, batch routing and 40-point DTR follow-up."""
from __future__ import annotations
import argparse, csv, io, json, os, shlex, subprocess, sys, tomllib, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.paths import input_path
from evaluation.smoothness import noise_source as ns
from evaluation.smoothness.infer import slice_graph_cache
from evaluation.smoothness.score import npy,unpack,partitions,masked
from evaluation.smoothness.metrics import taylor_residual,frobenius
from evaluation.smoothness.noise_baseline import projection,monte_carlo,signed_records
from evaluation.spectral_s2 import TARGETS,output_index
from evaluation.spectral import partition_masks,power_spectrum
ROOT=ns.ROOT
EXP=ROOT/'experiments/fp64-noise-validation'
SUMMARY=ROOT/'results/summaries/fp64-noise-validation'
PROTOCOL='fp64-noise-validation-v1'
SCRIPT=Path(__file__).resolve()
NODE='qdd10nb24a04g1'

def merge_graph(destination,groups):
    """Copy physical NPY payloads byte for byte; change only routing metadata."""
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    rows=[]; nodes=[];edges=[]
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_STORED) as out:
        metadata=False
        for source,selected in groups:
            with zipfile.ZipFile(source) as z:
                if not metadata:
                    for name in z.namelist():
                        if not name.split(':')[0].isdigit() and name not in {'__num_graphs__.npy','__info__:structure_num.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:all_structure_id.npy'}:
                            out.writestr(name,z.read(name))
                    metadata=True
                for old,r in selected:
                    j=len(rows);fields=[name for name in z.namelist() if name.startswith(f'{old}:')]
                    for name in fields:
                        payload=z.read(name);field=name.split(':',1)[1]
                        if field=='structure_id.npy':
                            b=io.BytesIO();np.save(b,np.asarray(r['state_id']),allow_pickle=False);payload=b.getvalue()
                        out.writestr(f'{j}:{field}',payload)
                    nodes.append(len(npy(z,f'{old}:x.npy')));edges.append(npy(z,f'{old}:edge_index.npy').shape[1]);rows.append(r)
        for name,v in [('__num_graphs__.npy',np.asarray(len(rows),dtype=np.int64)),('__info__:structure_num.npy',np.asarray(len(rows),dtype=np.int64)),('__info__:node_num_list.npy',np.asarray(nodes,dtype=np.int64)),('__info__:edge_num_list.npy',np.asarray(edges,dtype=np.int64)),('__info__:all_structure_id.npy',np.asarray([r['state_id'] for r in rows]))]:
            b=io.BytesIO();np.save(b,v,allow_pickle=False);out.writestr(name,b.getvalue())
    return rows

def prepare():
    path=EXP/'manifest.json'
    if path.exists():return ns.read(path)
    plan=ns.read(ns.EXPERIMENT/'manifest.json');new={'protocol_id':PROTOCOL,'created':ns.stamp(),'node':NODE,'models':[],'source_sha256':{},'seed':20261008,'monte_carlo_repeats':10000}
    for model in plan['models']:
        material,run=model['material'],model['run_id'];out=ROOT/'results'/material/PROTOCOL/run
        formal=ROOT/'results'/material/'se-taylor-v1'/run/'manifest.json';m=ns.read(formal)
        zero=plan['inputs'][material]['profiles']['zero40'];zg=Path(zero['graph_path'])
        pg=input_path(m['profiles']['perturbations']['graph_path'])
        zrows=[(i,dict(r,kind='zero',source_id=r['structure_id'])) for i,r in enumerate(zero['records'])]
        prows=[(i,dict(r,kind='dtr',structure_id=str(r['source_id']))) for i,r in enumerate(m['profiles']['perturbations']['records']) if r['direction'] in ('tangent_1','tangent_2')]
        assert len(zrows)==40 and len(prows)==48
        groups=[(zg,zrows),(pg,prows)];circle=None
        if (material,run,ns.focal(material)) in TARGETS:
            cp=ROOT/'results'/material/'spec-rough-v1-s2'/run/'manifest.json';circle=ns.read(cp)
            groups.append((Path(circle['graph']),[(i,dict(r,kind='circle')) for i,r in enumerate(circle['records'])]))
            new['source_sha256'][str(cp)]=ns.file_hash(cp)
        dataset=f'{material}-fp64-followup-{model["checkpoint"]["absolute_basis_num"]}-{model["checkpoint"]["basis_type"]}'
        graph=out/'inputs/combined/graph'/f'{dataset}.infer-{m["graph_type"]}.memory.npz'
        rows=merge_graph(graph,groups)
        profile={'graph_path':str(graph),'sha256':ns.file_hash(graph),'dataset':dataset,'records':rows}
        # Use two genuinely distinct retained validation structures, with their original IDs.
        sidlist=[str(s['structure_id']) for s in m['structures']][:2]
        selected=[next((i,r) for i,r in zrows if r['source_id']==sid) for sid in sidlist]
        bd=f'{material}-batch-routing-validation';bg=out/'inputs/batch/graph'/f'{bd}.infer-{m["graph_type"]}.memory.npz'
        brows=merge_graph(bg,[(zg,[(i,dict(r,state_id=r['source_id'],kind='batch')) for i,r in selected])])
        batch={'graph_path':str(bg),'sha256':ns.file_hash(bg),'dataset':bd,'records':brows}
        configs=[]
        for name,case,pr in [('fp64',{'name':'N3-followup','float_type':'fp64'},profile),('batch1',{'name':'batch1','batch_size':1},batch),('batch2',{'name':'batch2','batch_size':2},batch)]:
            directory=out/'jobs'/name;directory.mkdir(parents=True,exist_ok=True)
            config=directory/'config.toml';config.write_text(ns.config_for(model,case,pr,directory/'outputs'))
            configs.append({'name':name,'config':str(config),'sha256':ns.file_hash(config),'profile':pr,'directory':str(directory),'x64':name=='fp64'})
        trainpath=Path(model['checkpoint']['model_path'])/'train.toml';train=tomllib.loads(trainpath.read_text())
        splitpath=Path(model['checkpoint']['model_path']).parent/'dataset_split.json';split=ns.read(splitpath)
        # Stored split names vary by historical format; preserve exact source and verify membership separately.
        new['source_sha256'][str(splitpath)]=ns.file_hash(splitpath)
        new['source_sha256'][str(trainpath)]=ns.file_hash(trainpath)
        for source,_ in groups:new['source_sha256'][str(source)]=ns.file_hash(source)
        new['source_sha256'][str(formal)]=ns.file_hash(formal)
        new['models'].append({'material':material,'run_id':run,'out':str(out),'checkpoint':model['checkpoint'],'runtime_model':model['runtime_model'],'formal_manifest':str(formal),'circle':circle,'jobs':configs,'training_dataloader':train['data']['dataloader'],'validation_split':str(splitpath)})
    ns.save(path,new)
    return new

def submit():
    plan=prepare()
    for i,model in enumerate(plan['models']):
        directory=Path(model['out'])/'jobs';receipt=directory/'submission.json'
        if receipt.exists():continue
        script=directory/'submit.sh';commands=[]
        for job in model['jobs']:
            args=[ns.RUNTIME,str(SCRIPT),'run','--model-index',str(i),'--setting',job['name']]
            commands.append(shlex.join(args))
        script.write_text(f'''#!/bin/bash
#SBATCH --job-name=fp64-{model['material']}-{model['checkpoint']['basis_type']}-{model['checkpoint']['absolute_basis_num']}
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR={directory}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR={directory}/jax-cache
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='{ns.FLAGS}'
export PYTHONPATH='{ns.GUARD}:{ROOT}/code'
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
'''+'\n'.join(commands)+'\n')
        subprocess.run(['bash','-n',str(script)],check=True)
        subprocess.run(['sbatch','--test-only',str(script)],check=True,capture_output=True)
        result=subprocess.check_output(['sbatch','--parsable',str(script)],text=True).strip().split(';')[0]
        ns.save(receipt,{'job_id':result,'submitted':ns.stamp(),'script_sha256':ns.file_hash(script)})
        print(model['material'],model['run_id'],result,flush=True)

def run(index,setting):
    model=ns.read(EXP/'manifest.json')['models'][index];job=next(j for j in model['jobs'] if j['name']==setting)
    directory=Path(job['directory']);status=directory/'status.json'
    if status.exists() and ns.read(status)['status']=='done':return
    if ns.file_hash(job['profile']['graph_path'])!=job['profile']['sha256'] or ns.file_hash(job['config'])!=job['sha256']:raise ValueError('Input or config changed')
    env=os.environ.copy();env['JAX_ENABLE_X64']='1' if job['x64'] else '0'
    if not job['x64']:
        import shutil
        source=ns.model_root(model['material'],model['run_id'])/'jobs/gpu/jax-cache'
        cache=Path(model['out'])/'jobs/batch-cache'
        if not cache.exists():shutil.copytree(source,cache,copy_function=shutil.copy2)
        env['JAX_COMPILATION_CACHE_DIR']=str(cache)
        ns.save(directory/'cache-provenance.json',{'source':str(source),'destination':str(cache),'policy':'read-only copy of retained A1 cache'})
    with (directory/'inference.log').open('w') as log:
        result=subprocess.run([ns.RUNTIME,str(ns.SCRIPT),'infer','--config',job['config'],'--receipt',str(directory/'runtime.json')],env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        ns.save(status,{'status':'failed','returncode':result.returncode});raise RuntimeError(f'{setting} failed; see {directory}/inference.log')
    files=output_index(directory,[r['state_id'] for r in job['profile']['records']])
    import h5py
    raws=[]
    for sid,path in files.items():
        with h5py.File(path) as h:dtype=str(h['entries'].dtype)
        if job['x64'] and dtype!='complex128':raise ValueError('Actual fp64 dtype not confirmed')
        raws.append({'state_id':sid,'path':str(path),'sha256':ns.file_hash(path),'dtype':dtype})
    ns.save(directory/'raw-predictions.json',raws);ns.save(status,{'status':'done','raw_predictions':len(raws),'finished':ns.stamp()})
    print(model['run_id'],setting,'done',len(raws),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','run']);p.add_argument('--model-index',type=int);p.add_argument('--setting');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='submit':submit()
    else:run(a.model_index,a.setting)
