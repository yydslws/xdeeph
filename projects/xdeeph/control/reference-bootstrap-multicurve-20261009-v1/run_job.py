from tasklib import *
import shutil,tomllib,re,subprocess,zipfile
def main(label):
    entry=next(r for r in read(C/'job-plan.json') if r['label']==label);dest=Path(entry['directory']);source=Path(entry['source_model']);model=dest/'runtime-model';model.mkdir()
    protected={};epochdirs=list((source/'params/best.pytree').glob('epoch_*'));assert len(epochdirs)==1,epochdirs;epoch=int(epochdirs[0].name.split('_')[1])
    for n in ['train.toml','variables.json']:shutil.copy2(source/n,model/n)
    for n in ['params','states']:
        src=source/n/'best.pytree'
        if src.exists():shutil.copytree(src,model/n/'best.pytree',copy_function=shutil.copy2)
    for p in model.rglob('*'):
        if p.is_file():
            original=source/p.relative_to(model);protected[str(original)]=sha(original);assert sha(p)==protected[str(original)] and p.stat().st_ino!=original.stat().st_ino
    text=(model/'train.toml').read_text();cfg=tomllib.loads(text)
    if entry['material']=='NiBr2' and 'vr_focus_size' not in cfg.get('model',{}).get('advanced',{}):
        marker='[model.advanced]\n';assert marker in text;(model/'train.toml').write_text(text.replace(marker,marker+'vr_focus_size = 256\n',1))
    validation_mae=entry.get('validation_mae')
    log=source.parent/'deepx.log'
    if entry['training_job']:
        # Bind to the retained best epoch, not merely the latest checkpoint.
        val=[]
        for line in log.read_text().splitlines():
            if re.search(rf'\bEpoch\s+{epoch}\b',line) and 'Val-Loss' in line:
                match=re.search(r'Val-Loss\s*[:=]?\s*([0-9.eE+-]+)',line)
                if match:val.append(float(match[1]))
        assert val,('missing best epoch validation metric',epoch,log);validation_mae=val[-1];protected[str(log)]=sha(log)
    save(dest/'model-provenance.json',dict(source_model=str(source),private_copy=str(model),epoch=epoch,validation_mae=validation_mae,source_hashes=protected,training_job=entry['training_job'],settings='N3 fp64 CPU batch_size=1 float64 magnetic input'))
    for profile in entry['profiles']:
        location=dest/profile;job=location/'job';job.mkdir(parents=True);inputs=job/'inputs';inputs.mkdir();graph=Path(profile_graph(entry,profile));(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
        cache_source=Path(entry['cache_source'])
        if entry['kind']=='DTR':
            # A completed task-local CPU run with the same basis provides a warmer cache.
            # Copy it; never point JAX at the retained source cache or mutate that run.
            for other in read(C/'job-plan.json'):
                if other['kind']=='DTR' and other['basis']==entry['basis'] and other['label']!=entry['label']:
                    otherdir=Path(other['directory']);candidate=otherdir/'DTR/job/inputs/.jax_jit_cache'
                    if (otherdir/'source-integrity.json').exists() and candidate.is_dir():
                        assert all('cpu' in d.lower() for d in read(otherdir/'DTR/job/runtime.json')['devices'])
                        cache_source=candidate;break
        save(job/'cache-reuse.json',dict(source=str(cache_source),policy='private copy of completed same-basis CPU cache where available; source never modified'))
        if cache_source.exists():shutil.copytree(cache_source,inputs/'.jax_jit_cache',copy_function=shutil.copy2)
        else:(inputs/'.jax_jit_cache').mkdir()
        with zipfile.ZipFile(graph) as archive:
            states=int(read_npy(archive,'__num_graphs__.npy'))
            for i in range(states):assert read_npy(archive,f'{i}:magmom.npy').dtype==np.float64
        save(job/'graph-input-audit.json',dict(states=states,all_magmom_float64=True,graph=str(graph),graph_sha256=sha(graph)))
        template=Path(entry['config_template']);t=template.read_text();parsed=tomllib.loads(t);protected[str(template)]=sha(template);protected[str(graph)]=sha(graph)
        changes=[(parsed['data']['inputs_dir'],str(inputs)),(parsed['data']['outputs_dir'],str(job/'outputs')),(parsed['model']['model_dir'],str(model)),(f'load_model_epoch = {parsed["model"]["load_model_epoch"]}',f'load_model_epoch = {epoch}'),(f'random_seed = {parsed["system"]["random_seed"]}',f'random_seed = {entry["seed"]}'),(f'device = "{parsed["system"]["device"]}"','device = "cpu"'),(f'dataset_name = "{parsed["data"]["graph"]["dataset_name"]}"',f'dataset_name = "{graph.name.split(".infer-")[0]}"')]
        for a,b in changes:t=t.replace(a,b)
        config=job/'config.toml';config.write_text(t);effective=tomllib.loads(t)
        assert effective['system']['float_type']=='fp64' and effective['system']['device']=='cpu' and effective['data']['dataloader']['batch_size']==1 and effective['model']['diffusion_iterations']==2 and effective['process']['infer']['target_symmetrize']
        env=os.environ.copy();env.update(JAX_ENABLE_X64='1',JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',JAX_COMPILATION_CACHE_DIR=str(inputs/'.jax_jit_cache'))
        cmd=['/share/lws/environments/deeph-xlafix/bin/python',str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',str(config),'--receipt',str(job/'runtime.json')]
        with (job/'inference.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'analyze_job.py'),label,profile],env=env,check=True)
    failures=[p for p,h in protected.items() if sha(p)!=h];assert not failures,failures
    save(dest/'source-integrity.json',dict(all_consumed_sources_unchanged=True,CPU_only=True,source_hashes=protected))
def profile_graph(entry,profile):
    if entry['kind']=='DTR':return read(entry['reference_manifest'])['combined_graph']
    if profile=='old-circle':return read(ROOT/'control/energy-validation-20261009-v1/energy-plan.json')['circle_graph']
    return read(C/'input-plan.json')['graph']
if __name__=='__main__':main(sys.argv[1])
