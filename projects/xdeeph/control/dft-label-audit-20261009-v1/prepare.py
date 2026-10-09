from audit_support import *
import zipfile,io,shutil,shlex,subprocess,tomllib
import numpy as np
from evaluation.smoothness.infer import config_text
OUT.mkdir();source=ROOT/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
previous=load(ROOT/'control/energy-population-20261009-v1/plan.json');splitpath=ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json';split=load(splitpath)
reused_train=[r['structure_id'] for r in previous['structures'] if r['partition']=='train'];missing=[str(s) for s in split['train'] if str(s) not in reused_train];assert len(missing)==280
protected={str(p):sha(p) for p in [ROOT/'HANDOFF.md',splitpath,ROOT/'results/summaries/basis-size-comparison/NiBr2.csv']}
protected[str(source)]=load(ROOT/'control/energy-population-20261009-v1/protected-sources.json')[str(source)]
for m in previous['models']:
    for p in [Path(m['directory'])/'eigenvalues.npz',Path(m['directory'])/'runtime.json']:protected[str(p)]=sha(p)
for p in [Path(previous['root'])/'reference/eigenvalues.npz',Path(previous['root'])/'sampled-pairs.csv',Path(previous['root'])/'summary/per-structure-energy-errors.csv']:
    protected[str(p)]=sha(p)
graph=OUT/'inputs/graph/NiBr2-train-rest-x64.infer-HSwithM.memory.npz';graph.parent.mkdir(parents=True)
with zipfile.ZipFile(source) as z,zipfile.ZipFile(graph,'w',compression=zipfile.ZIP_STORED) as dest:
    ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));idx={s:i for i,s in enumerate(ids)};assert len(ids)==500
    override={'__num_graphs__.npy','__info__:structure_num.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:all_structure_id.npy'}
    for name in z.namelist():
        if not name.split(':')[0].isdigit() and name not in override:dest.writestr(name,z.read(name))
    nodes=[];edges=[]
    for i,s in enumerate(missing):
        oi=idx[s]
        for zi in z.infolist():
            if not zi.filename.startswith(f'{oi}:'):continue
            field=zi.filename.split(':',1)[1];payload=z.read(zi.filename)
            if field=='magmom.npy':payload=npy_bytes(np.load(io.BytesIO(payload),allow_pickle=False).astype(np.float64))
            dest.writestr(f'{i}:{field}',payload)
        nodes.append(27);edges.append(len(read_npy(z,f'{oi}:edge_key.npy')))
        if i%50==0:print('train graph',i,flush=True)
    for name,v in [('__num_graphs__.npy',np.asarray(280,dtype=np.int64)),('__info__:structure_num.npy',np.asarray(280,dtype=np.int64)),('__info__:node_num_list.npy',np.asarray(nodes,dtype=np.int64)),('__info__:edge_num_list.npy',np.asarray(edges,dtype=np.int64)),('__info__:all_structure_id.npy',np.asarray(missing))]:dest.writestr(name,npy_bytes(v))
membership={str(s):p for p,ss in split.items() for s in ss};records=[dict(structure_id=s,source_index=i,partition=membership[s]) for i,s in enumerate(ids)]
new=dict(source=str(source),graph=str(graph),all_structures=records,training_missing=missing,training_reused=reused_train,previous_plan=str(ROOT/'control/energy-population-20261009-v1/plan.json'),split=str(splitpath),models=[],energy_unit=UNIT)
def script(dest,name,command):
    text=f'''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
export JAX_COMPILATION_CACHE_DIR={dest}/jax-cache
export TMPDIR={dest}/tmp PYTHONPYCACHEPREFIX={dest}/tmp/pycache
export PYTHONPATH={ROOT}/control/energy-validation-20261009-v1/runtime-deps:{ROOT}/code
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
{command}
'''
    p=dest/'submit.sh';p.write_text(text);subprocess.run(['bash','-n',str(p)],check=True);return p
for run in ['capacity-scan-gaussian-n96','capacity-scan-gaussian-n96-long']:
    m=next(m for m in previous['models'] if m['run_id']==run);dest=OUT/'models'/run;dest.mkdir(parents=True);inputs=dest/'inputs';inputs.mkdir();(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
    shutil.copytree(Path(m['directory'])/'inputs/.jax_jit_cache',inputs/'.jax_jit_cache')
    config=config_text('NiBr2',run,'N3',dest/'outputs',Path(m['runtime_model']),inputs_dir=inputs,dataset='NiBr2-train-rest-x64').replace('float_type = "fp32"','float_type = "fp64"').replace('device = "gpu*1"','device = "cpu"')
    (dest/'config.toml').write_text(config);check=subprocess.run(['/share/lws/environments/deeph-xlafix/bin/deeph','infer','--dry-run',str(dest/'config.toml')],capture_output=True,text=True);(dest/'preflight.log').write_text(check.stdout+check.stderr);assert check.returncode==0
    binding=checkpoint_binding('NiBr2',run);assert load(Path(binding['model_path']).parent/'dataset_split.json')==split
    command=shlex.join([RUNTIME,str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',str(dest/'config.toml'),'--receipt',str(dest/'runtime.json')])+'\n'+shlex.join([PYTHON,str(C/'compute.py'),'model',run])
    p=script(dest,'label-train-'+m['label'],command);new['models'].append(dict(run_id=run,label=m['label'],directory=str(dest),previous_directory=m['directory'],script=str(p),formal_mae=float(m['formal_row']['validation_mae'])))
    for f in Path(m['runtime_model']).rglob('*'):
        if f.is_file() and 'states' not in f.parts:protected[str(f)]=sha(f)
ref=OUT/'dft';ref.mkdir();refscript=script(ref,'label-all500-DFT',shlex.join([PYTHON,str(C/'scan_labels.py')])+'\n'+shlex.join([PYTHON,str(C/'compute.py'),'reference']))
save(C/'plan.json',new);save(C/'protected-sources.json',protected);write(OUT/'all-structures.csv',records)
receipt=dict(reference=dict(job_id=subprocess.check_output(['sbatch','--parsable',str(refscript)],text=True).strip(),script=str(refscript)),models=[]);save(C/'submission.json',receipt)
for m in new['models']:
    jid=subprocess.check_output(['sbatch','--parsable',m['script']],text=True).strip();receipt['models'].append(dict(label=m['label'],job_id=jid));save(C/'submission.json',receipt);print('submitted',m['label'],jid,flush=True)
print('DFT',receipt['reference']['job_id'],flush=True)
