from task import *
import zipfile,shutil,subprocess,shlex,tomllib
def script(path,label,command,cpus=8,mem='24G',hours=4):
    path.parent.mkdir(parents=True,exist_ok=True)
    text=f'''#!/bin/bash
#SBATCH --job-name=rex-{label}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={hours:02d}:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output={path.parent}/slurm-%j.out
#SBATCH --error={path.parent}/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH={ROOT}/control/energy-validation-20261009-v1/runtime-deps:{ROOT}/code
export TMPDIR={path.parent}/tmp PYTHONPYCACHEPREFIX={path.parent}/tmp/pycache
export MPLCONFIGDIR={path.parent}/tmp/matplotlib
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
{command}
'''
    with path.open('x') as f:f.write(text)
    subprocess.run(['bash','-n',str(path)],check=True)
    check=subprocess.run(['sbatch','--test-only',str(path)],capture_output=True,text=True)
    assert check.returncode==0,check.stderr
    return str(path)
def submit(path,dependency=None):
    args=['sbatch','--parsable']
    if dependency:args+=['--dependency=afterok:'+':'.join(map(str,dependency))]
    result=subprocess.run(args+[str(path)],capture_output=True,text=True);assert result.returncode==0,result.stderr
    return result.stdout.strip().split(';')[0]
def main():
    OUT.mkdir(exist_ok=False)
    splitpath=ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json';split=read(splitpath)
    population=read(ROOT/'control/energy-population-20261009-v1/plan.json')
    oldplan=read(ROOT/'control/reference-bootstrap-multicurve-20261009-v1/job-plan.json')
    audit=read(ROOT/'control/dft-label-audit-20261009-v1/plan.json')
    source=Path(audit['source'])
    protected={str(p):sha(p) for p in [ROOT/'HANDOFF.md',ROOT/'AGENTS.md',splitpath,ROOT/'results/summaries/basis-size-comparison/NiBr2.csv',ROOT/'results/NiBr2/model-implied-exchange-20261010-v1/results.md',ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/fitted-regression-models.json']}
    # Reuse the verified float64 280-structure graph. Seeds need all 400 raw structures.
    seedids=list(map(str,split['validate']))+list(map(str,split['train']))
    graph=OUT/'inputs/graph/NiBr2-seed-400-x64.infer-HSwithM.memory.npz';graph.parent.mkdir(parents=True)
    with zipfile.ZipFile(source) as z,zipfile.ZipFile(graph,'w',compression=zipfile.ZIP_STORED) as dest:
        ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));ix={s:i for i,s in enumerate(ids)}
        override={'__num_graphs__.npy','__info__:structure_num.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:all_structure_id.npy'}
        index={i:[] for i in range(len(ids))}
        for name in z.namelist():
            prefix=name.split(':',1)[0]
            if prefix.isdigit():index[int(prefix)].append(name)
            elif name not in override:dest.writestr(name,z.read(name))
        nodes=[];edges=[]
        for ni,sid in enumerate(seedids):
            oi=ix[sid]
            for name in index[oi]:
                field=name.split(':',1)[1];payload=z.read(name)
                if field=='magmom.npy':payload=npy_bytes(read_npy(z,name).astype(np.float64))
                dest.writestr(f'{ni}:{field}',payload)
            nodes.append(len(read_npy(z,f'{oi}:x.npy')));edges.append(len(read_npy(z,f'{oi}:edge_key.npy')))
            if ni%100==0:print('seed graph',ni,flush=True)
        for name,val in [('__num_graphs__.npy',np.asarray(400,dtype=np.int64)),('__info__:structure_num.npy',np.asarray(400,dtype=np.int64)),('__info__:node_num_list.npy',np.array(nodes)),('__info__:edge_num_list.npy',np.array(edges)),('__info__:all_structure_id.npy',np.array(seedids))]:dest.writestr(name,npy_bytes(val))
    specs=[]
    for m in population['models']:
        original=next(x for x in oldplan if x['label']==m['label'])
        complete=m['label'] in ['G96-short','G96-long']
        specs.append(dict(label=m['label'],run_id=m['run_id'],source_model=original['source_model'],template=str(Path(m['directory'])/'config.toml'),cache=str(Path(m['directory'])/'inputs/.jax_jit_cache'),graph=audit['graph'],required_inference=not complete,new_structure_count=0 if complete else 280,ids=list(map(str,split['train'])),existing_spectra=[str(Path(m['directory'])/'eigenvalues.npz')]+([str(ROOT/f'results/NiBr2/dft-label-audit-20261009-v1/models/{m["run_id"]}/eigenvalues.npz')] if complete else []),dependency_job=None,seed=42))
    for label in ['G96-short-seed43','G96-short-seed44','G96-long-seed43','G96-long-seed44']:
        m=next(x for x in oldplan if x['label']==label)
        specs.append(dict(label=label,run_id=None,source_model=m['source_model'],template=m['config_template'],cache=m['cache_source'],graph=str(graph),required_inference=True,new_structure_count=400,ids=seedids,existing_spectra=[],dependency_job=m['dependency_job'],seed=m['seed']))
    for m in specs:
        dest=OUT/'models'/m['label'];dest.mkdir(parents=True);m['directory']=str(dest)
        for p in m['existing_spectra']:protected[p]=sha(p)
        if m['required_inference']:
            m['data_script']=script(dest/'data-submit.sh',m['label'],shlex.join(['/share/lws/environments/deeph/bin/python',str(C/'run_data.py'),m['label']]))
        else:m['data_script']=None
        m['fit_script']=script(dest/'fit-submit.sh','fit-'+m['label'],shlex.join(['/share/lws/environments/deeph/bin/python',str(C/'fit_model.py'),m['label']]),cpus=4,mem='8G',hours=4)
    protected[str(graph)]=sha(graph);protected[audit['graph']]=sha(audit['graph'])
    save(C/'protected-sources.json',protected)
    save(C/'plan.json',dict(models=specs,split=str(splitpath),raw_source=str(source),energy_unit=UNIT,filling=288,k_grid='equal 4x4',new_predictions_current=3600,new_predictions_long_seed=800,old_results_and_HANDOFF_read_only=True))
    # Preflight validates CPU/N3/shape settings without loading every checkpoint.
    for m in specs:
        cfg=tomllib.loads(Path(m['template']).read_text())
        assert cfg['system']['float_type']=='fp64' and cfg['system']['device']=='cpu' and cfg['data']['dataloader']['batch_size']==1
        assert cfg['model']['diffusion_iterations']==2 and cfg['process']['infer']['target_symmetrize']
    receipt=[]
    save(C/'preflight.json',dict(passed=True,models=16,immediate_models=14,CPU_only=True,allocated_GPUs=0,settings='N3 fp64 batch_size=1 float64 magnetic input'))
    for m in specs:
        dataid=submit(m['data_script'],[m['dependency_job']] if m['dependency_job'] else None) if m['data_script'] else None
        fitid=submit(m['fit_script'],[dataid] if dataid else None)
        receipt.append(dict(label=m['label'],data_job=dataid,fit_job=fitid,training_dependency=m['dependency_job'],CPU_only=True,allocated_GPUs=0))
        # Exclusive receipts survive an interrupted submission.
        save(C/f'submission-{m["label"]}.json',receipt[-1]);print('submitted',receipt[-1],flush=True)
    save(C/'submissions.json',receipt)
    for mode,selected in [('current',[r for r in receipt if r['training_dependency'] is None]),('full',receipt)]:
        dest=OUT/'aggregation-jobs'/mode
        path=script(dest/'submit.sh','report-'+mode,shlex.join(['/share/lws/environments/deeph/bin/python',str(C/'aggregate.py'),mode]),cpus=1,mem='4G',hours=1)
        # Full summary also needs the existing long-seed rotation curves.
        deps=[r['fit_job'] for r in selected]+(['16770','16772'] if mode=='full' else [])
        jid=submit(path,deps);save(C/f'aggregation-{mode}.json',dict(mode=mode,job_id=jid,dependencies=deps,CPU_only=True));print('aggregate',mode,jid,flush=True)
if __name__=='__main__':main()

