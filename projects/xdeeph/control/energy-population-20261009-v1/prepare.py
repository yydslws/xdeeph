import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import sys,json,csv,io,zipfile,hashlib,shutil,subprocess,shlex,tomllib
from pathlib import Path
from itertools import combinations
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';OUT=ROOT/'results/NiBr2/energy-population-20261009-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import read_npy,npy_bytes
from evaluation.smoothness.infer import config_text
from common.paths import checkpoint_binding,file_sha256
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def write(p,rows):
    with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

OUT.mkdir();source=ROOT/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
old=json.loads((ROOT/'control/energy-validation-20261009-v1/energy-plan.json').read_text())
splitpath=ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json';split=json.loads(splitpath.read_text())
protected={str(p):file_sha256(p) for p in [ROOT/'HANDOFF.md',source,splitpath,ROOT/'results/summaries/basis-size-comparison/NiBr2.csv']}
rng=np.random.default_rng(20261009);valid=list(map(str,split['validate']));train=list(map(str,rng.choice(split['train'],20,replace=False)));assert len(valid)==100 and len(set(train))==20
ids=valid+train;records=[dict(structure_id=s,partition='validate' if i<100 else 'train',index=i) for i,s in enumerate(ids)]
vp=list(combinations(valid,2));tp=list(combinations(train,2))
vsel=rng.choice(len(vp),500,replace=False);tsel=rng.choice(len(tp),500,replace=True)
pairrows=[dict(partition='validate',draw=i,A=vp[n][0],B=vp[n][1],sampling='without_replacement') for i,n in enumerate(vsel)]+[dict(partition='train',draw=i,A=tp[n][0],B=tp[n][1],sampling='with_replacement') for i,n in enumerate(tsel)]
write(OUT/'sampled-pairs.csv',pairrows);write(OUT/'structures.csv',records)
write(OUT/'train-all-190-pairs.csv',[dict(A=a,B=b) for a,b in tp])
graph=OUT/'inputs/graph/NiBr2-population-x64.infer-HSwithM.memory.npz';graph.parent.mkdir(parents=True)
with zipfile.ZipFile(source) as z,zipfile.ZipFile(graph,'w',compression=zipfile.ZIP_STORED) as dest:
    sourceids=read_npy(z,'__info__:all_structure_id.npy');index={str(s):i for i,s in enumerate(sourceids)}
    override={'__num_graphs__.npy','__info__:structure_num.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:all_structure_id.npy'}
    for name in z.namelist():
        if not name.split(':')[0].isdigit() and name not in override:dest.writestr(name,z.read(name))
    nodes=[];edges=[];overlapsha=None;invariants={};fieldhashes=[]
    for ni,sid in enumerate(ids):
        oi=index[sid]
        for zi in z.infolist():
            if not zi.filename.startswith(f'{oi}:'):continue
            field=zi.filename.split(':',1)[1];payload=z.read(zi.filename)
            if field=='magmom.npy':payload=npy_bytes(np.load(io.BytesIO(payload),allow_pickle=False).astype(np.float64))
            if field in ['lattice.npy','pos.npy','x.npy','edge_key.npy','shape_mask.npy','overlap.npy']:
                digest=hashlib.sha256(payload).hexdigest()
                if field not in invariants:invariants[field]=digest
                assert invariants[field]==digest,(sid,field)
            dest.writestr(f'{ni}:{field}',payload)
            fieldhashes.append(dict(structure_id=sid,field=field,sha256=hashlib.sha256(payload).hexdigest()))
        nodes.append(len(read_npy(z,f'{oi}:x.npy')));edges.append(read_npy(z,f'{oi}:edge_key.npy').shape[0])
        if ni%20==0:print('graph',ni,sid,flush=True)
    for name,v in [('__num_graphs__.npy',np.asarray(120,dtype=np.int64)),('__info__:structure_num.npy',np.asarray(120,dtype=np.int64)),('__info__:node_num_list.npy',np.asarray(nodes,dtype=np.int64)),('__info__:edge_num_list.npy',np.asarray(edges,dtype=np.int64)),('__info__:all_structure_id.npy',np.asarray(ids))]:dest.writestr(name,npy_bytes(v))
save(C/'input-field-hashes.json',fieldhashes)
plan=dict(root=str(OUT),graph=str(graph),source=str(source),structures=records,random_seed=20261009,energy_unit='原始单位（推断为 eV）',filling=288,models=[],invariant_field_hashes=invariants,k_fractional=[[i/4,j/4,0] for i in range(4) for j in range(4)])
runtime='/share/lws/environments/deeph-xlafix/bin/python';python='/share/lws/environments/deeph/bin/python'
def script(dest,name,cpus,commands):
    text=f'''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS={cpus}
export PYTHONPATH={ROOT}/control/energy-validation-20261009-v1/runtime-deps:{ROOT}/code
export TMPDIR={dest}/tmp PYTHONPYCACHEPREFIX={dest}/tmp/pycache
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX"
'''+commands+'\n'
    p=dest/'submit.sh';p.write_text(text);subprocess.run(['bash','-n',str(p)],check=True);return p
for m in old['models']:
    run=m['run_id'];dest=OUT/'models'/run;dest.mkdir(parents=True);inputs=dest/'inputs';inputs.mkdir();(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
    sp=Path(checkpoint_binding('NiBr2',run)['model_path']).parent/'dataset_split.json';assert json.loads(sp.read_text())==split;protected[str(sp)]=file_sha256(sp)
    model=Path(m['runtime_model'])
    for f in model.rglob('*'):
        if f.is_file() and 'states' not in f.parts:protected[str(f)]=file_sha256(f)
    # Copy warm CPU caches, then only the fresh per-run cache is writable.
    oldcache=Path(m['jobs']['validation']['directory'])/'inputs/.jax_jit_cache'
    shutil.copytree(oldcache,inputs/'.jax_jit_cache')
    config=config_text('NiBr2',run,'N3',dest/'outputs',model,inputs_dir=inputs,dataset='NiBr2-population-x64').replace('float_type = "fp32"','float_type = "fp64"').replace('device = "gpu*1"','device = "cpu"')
    (dest/'config.toml').write_text(config);parsed=tomllib.loads(config);assert parsed['data']['dataloader']['batch_size']==1 and parsed['system']['float_type']=='fp64'
    chk=subprocess.run(['/share/lws/environments/deeph-xlafix/bin/deeph','infer','--dry-run',str(dest/'config.toml')],capture_output=True,text=True);(dest/'preflight.log').write_text(chk.stdout+chk.stderr);assert chk.returncode==0
    command=shlex.join([runtime,str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',str(dest/'config.toml'),'--receipt',str(dest/'runtime.json')])+'\n'+shlex.join([python,str(C/'compute_spectra.py'),'model',run])
    jobscript=script(dest,'population-'+m['label'],4,command)
    plan['models'].append(dict(run_id=run,label=m['label'],formal_row=m['formal_row'],runtime_model=str(model),directory=str(dest),script=str(jobscript)))
save(C/'protected-sources.json',protected);save(C/'plan.json',plan)
reference=OUT/'reference';reference.mkdir();refscript=script(reference,'population-DFT',8,shlex.join([python,str(C/'compute_spectra.py'),'reference']))
receipt=dict(reference=dict(script=str(refscript),job_id=subprocess.check_output(['sbatch','--parsable',str(refscript)],text=True).strip()),models=[])
save(C/'submission.json',receipt)
for m in plan['models']:
    jid=subprocess.check_output(['sbatch','--parsable',m['script']],text=True).strip();receipt['models'].append(dict(label=m['label'],run_id=m['run_id'],job_id=jid));save(C/'submission.json',receipt);print('submitted',m['label'],jid,flush=True)
print('reference',receipt['reference']['job_id'],flush=True)
