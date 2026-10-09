from tasklib import *
import subprocess
def add(entries,entry):
    dest=OUT/'jobs'/entry['label'];dest.mkdir(parents=True);entry['directory']=str(dest);entries.append(entry)
def main():
    entries=[];plan=read(ROOT/'control/energy-validation-20261009-v1/energy-plan.json')
    for m in plan['models']:
        job=Path(m['jobs']['validation']['directory'])
        add(entries,dict(label=m['label'],material='NiBr2',kind='energy',source_model=m['runtime_model'],seed=42,training_job=None,profiles=['multicircle'],config_template=str(job/'config.toml'),cache_source=str(job/'inputs/.jax_jit_cache'),validation_mae=float(m['formal_row']['validation_mae'])))
    seedshort=read(ROOT/'control/heisenberg-reference-20261009-v1/seed-submission.json')
    for m in seedshort:
        job=Path(m['directory'])/'job'
        add(entries,dict(label=m['label'],material='NiBr2',kind='energy',source_model=str(Path(m['directory'])/'runtime-model'),seed=m['seed'],training_job=None,profiles=['multicircle'],config_template=str(job/'config.toml'),cache_source=str(job/'inputs/.jax_jit_cache'),validation_mae=m['validation_mae']))
    oldjob=Path(plan['models'][0]['jobs']['validation']['directory'])
    for seed,jid in [(43,'16650'),(44,'16652')]:
        base=ROOT/f'control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed{seed}/outputs';models=list(base.glob('*/model'));assert len(models)==1
        add(entries,dict(label=f'G96-long-seed{seed}',material='NiBr2',kind='energy',source_model=str(models[0]),seed=seed,training_job=jid,profiles=['multicircle','old-circle'],config_template=str(oldjob/'config.toml'),cache_source=str(oldjob/'inputs/.jax_jit_cache')))
    for basis,formal in [('G160','capacity-scan-gaussian-n160'),('G128','retrain-20261002-basis-gaussian-default128')]:
        for stage in ['short','long']:
            run=formal+('-long' if stage=='long' else '');reference=ROOT/f'results/CrI3/se-taylor-v1-fp64-x64in/{run}';job=reference/'job'
            for seed in [43,44]:
                name=f'CrI3-{basis}-{stage}-seed{seed}'
                if seed==43:
                    base=ROOT/f'control/fp64-x64in-followup-20261009/training-prepared/{name}/outputs';jid={('G128','short'):'16616',('G128','long'):'16614',('G160','short'):'16617',('G160','long'):'16615'}[basis,stage]
                else:
                    base=ROOT/f'control/energy-validation-20261009-v1/second-batch-cachefixed/{name}/outputs';jid={('G128','short'):'16653',('G128','long'):'16654',('G160','short'):'16647',('G160','long'):'16648'}[basis,stage]
                models=list(base.glob('*/model'));assert len(models)==1
                add(entries,dict(label=name,material='CrI3',basis=basis,stage=stage,kind='DTR',source_model=str(models[0]),seed=seed,training_job=jid,profiles=['DTR'],reference_manifest=str(reference/'manifest.json'),config_template=str(job/'config.toml'),cache_source=str(job/'inputs/.jax_jit_cache')))
    active=set(subprocess.check_output(['squeue','-h','-u','lws','-o','%i'],text=True).split())
    for entry in entries:entry['dependency_job']=entry['training_job'] if entry['training_job'] in active else None
    save(C/'job-plan.json',entries);submissions=[]
    for entry in entries:
        dest=Path(entry['directory']);script=f'''#!/bin/bash
#SBATCH --job-name=multi-{entry['label']}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output={dest}/slurm-%j.out
#SBATCH --error={dest}/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TMPDIR={dest}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
export PYTHONPATH={ROOT}/control/energy-validation-20261009-v1/runtime-deps:{ROOT}/code
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
/share/lws/environments/deeph/bin/python {C}/run_job.py {entry['label']}
'''
        path=dest/'submit.sh';path.write_text(script);check=subprocess.run(['sbatch','--test-only',str(path)],capture_output=True,text=True);assert check.returncode==0,check.stderr
        args=['sbatch','--parsable']
        if entry['dependency_job']:args.append('--dependency=afterok:'+entry['dependency_job'])
        result=subprocess.run(args+[str(path)],capture_output=True,text=True);assert result.returncode==0,result.stderr
        row=dict(label=entry['label'],job_id=result.stdout.strip().split(';')[0],dependency=('afterok:'+entry['dependency_job'] if entry['dependency_job'] else None),CPU_only=True,allocated_GPUs=0,profiles=entry['profiles']);submissions.append(row);print(json.dumps(row),flush=True)
        # Submission receipts are task-local state; never alter retained result files.
        (C/'submission-progress.json').write_text(json.dumps(submissions,indent=2))
    save(C/'submissions.json',submissions)
if __name__=='__main__':main()
