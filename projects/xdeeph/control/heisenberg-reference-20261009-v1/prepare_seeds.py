"""Preserve checkpoints and caches; prepare and submit CPU-only inference jobs."""
import sys,json,shutil,hashlib,subprocess,tomllib,zipfile,io
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/heisenberg-reference-20261009-v1';OUT=ROOT/'results/NiBr2/heisenberg-reference-20261009-v1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(exist_ok=False)
    old=ROOT/'results/NiBr2/energy-validation-x64in-20261009-v1'
    graph=old/'inputs/circle/graph/NiBr2-x64-circle.infer-HSwithM.memory.npz'
    with zipfile.ZipFile(graph) as z:
        for i in range(73):assert np.load(io.BytesIO(z.read(f'{i}:magmom.npy')),allow_pickle=False).dtype==np.float64
    protected={str(ROOT/'HANDOFF.md'):sha(ROOT/'HANDOFF.md'),str(graph):sha(graph)}
    entries=[]
    for seed,timestamp,mae in [(43,'2026-10-09_13-56-52',5.949386e-5),(44,'2026-10-09_13-56-54',7.400558e-5)]:
        label=f'G96-short-seed{seed}';dest=OUT/'seeds'/label;job=dest/'job';job.mkdir(parents=True)
        source=ROOT/f'control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-{label}/outputs/{timestamp}/model'
        model=dest/'runtime-model';model.mkdir()
        for name in ['train.toml','variables.json']:
            shutil.copy2(source/name,model/name)
        for name in ['params','states']:
            shutil.copytree(source/name/'best.pytree',model/name/'best.pytree',copy_function=shutil.copy2)
        for p in model.rglob('*'):
            if p.is_file():
                original=source/p.relative_to(model);protected[str(original)]=sha(original)
                assert sha(p)==protected[str(original)] and p.stat().st_ino!=original.stat().st_ino
        text=(model/'train.toml').read_text();value=tomllib.loads(text)
        if 'vr_focus_size' not in value.get('model',{}).get('advanced',{}):
            (model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
        jobinputs=job/'inputs';jobinputs.mkdir();(jobinputs/'graph').symlink_to(graph.parent,target_is_directory=True)
        cache_source=old/'validation/capacity-scan-gaussian-n96/job/inputs/.jax_jit_cache'
        shutil.copytree(cache_source,jobinputs/'.jax_jit_cache',copy_function=shutil.copy2)
        config=(old/'validation/capacity-scan-gaussian-n96/job/config.toml').read_text()
        config=config.replace('random_seed = 42',f'random_seed = {seed}').replace('NiBr2-x64-validation','NiBr2-x64-circle')
        originaljob=old/'validation/capacity-scan-gaussian-n96/job'
        config=config.replace(str(originaljob/'inputs'),str(jobinputs)).replace(str(originaljob/'outputs'),str(job/'outputs'))
        config=config.replace(str(ROOT/'tmp/runtime-models/NiBr2/capacity-scan-gaussian-n96-model'),str(model))
        (job/'config.toml').write_text(config)
        cfg=tomllib.loads(config);assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1
        script=f'''#!/bin/bash
#SBATCH --job-name=heis-{label}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir={job}
#SBATCH --output={job}/slurm-%j.out
#SBATCH --error={job}/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TMPDIR={dest}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776 JAX_COMPILATION_CACHE_DIR={jobinputs}/.jax_jit_cache
export PYTHONPATH={ROOT}/control/energy-validation-20261009-v1/runtime-deps:{ROOT}/code
/share/lws/environments/deeph-xlafix/bin/python {ROOT}/control/energy-validation-20261009-v1/infer_local_cache.py infer --config {job}/config.toml --receipt {job}/runtime.json
/share/lws/environments/deeph/bin/python {C}/seed_spectra.py {seed}
'''
        (job/'submit.sh').write_text(script)
        check=subprocess.run(['sbatch','--test-only',str(job/'submit.sh')],capture_output=True,text=True);assert check.returncode==0,check.stderr
        submitted=subprocess.run(['sbatch','--parsable',str(job/'submit.sh')],capture_output=True,text=True);assert submitted.returncode==0,submitted.stderr
        entry=dict(seed=seed,label=label,job_id=submitted.stdout.strip().split(';')[0],directory=str(dest),source_model=str(source),validation_mae=mae,settings='N3 fp64 CPU batch_size=1 float64 magmom',allocated_GPUs=0,copy_policy='only metadata and best params/states copied; retained source never altered')
        entries.append(entry);print(json.dumps(entry),flush=True)
        (C/'seed-submission.json').write_text(json.dumps(entries,indent=2))
    (C/'seed-source-hashes.json').write_text(json.dumps(protected,indent=2))
if __name__=='__main__':main()
