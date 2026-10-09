from task import *
import shutil,tomllib,subprocess,zipfile
def main(label):
    m=entry(label);dest=Path(m['directory']);source=Path(m['source_model']);model=dest/'runtime-model';model.mkdir()
    epochdirs=list((source/'params/best.pytree').glob('epoch_*'));assert len(epochdirs)==1
    epoch=int(epochdirs[0].name.split('_')[1]);hashes={}
    for name in ['train.toml','variables.json']:shutil.copy2(source/name,model/name)
    for name in ['params','states']:
        src=source/name/'best.pytree'
        if src.exists():shutil.copytree(src,model/name/'best.pytree',copy_function=shutil.copy2)
    for p in model.rglob('*'):
        if p.is_file():
            origin=source/p.relative_to(model);hashes[str(origin)]=sha(origin)
            assert sha(p)==hashes[str(origin)] and p.stat().st_ino!=origin.stat().st_ino
    text=(model/'train.toml').read_text();cfg=tomllib.loads(text)
    if 'vr_focus_size' not in cfg.get('model',{}).get('advanced',{}):
        marker='[model.advanced]\n';assert marker in text
        (model/'train.toml').write_text(text.replace(marker,marker+'vr_focus_size = 256\n',1))
    inputs=dest/'inputs';inputs.mkdir();graph=Path(m['graph']);(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
    shutil.copytree(m['cache'],inputs/'.jax_jit_cache',copy_function=shutil.copy2)
    with zipfile.ZipFile(graph) as z:
        ids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')))
        assert len(ids)==m['new_structure_count']
        assert all(read_npy(z,f'{i}:magmom.npy').dtype==np.float64 for i in range(len(ids)))
    template=Path(m['template']);text=template.read_text();cfg=tomllib.loads(text)
    replacements=[(cfg['data']['inputs_dir'],str(inputs)),(cfg['data']['outputs_dir'],str(dest/'outputs')),(cfg['model']['model_dir'],str(model)),(f'load_model_epoch = {cfg["model"]["load_model_epoch"]}',f'load_model_epoch = {epoch}'),(f'random_seed = {cfg["system"]["random_seed"]}',f'random_seed = {m["seed"]}'),(f'dataset_name = "{cfg["data"]["graph"]["dataset_name"]}"',f'dataset_name = "{graph.name.split(".infer-")[0]}"')]
    for a,b in replacements:text=text.replace(a,b)
    config=dest/'config.toml';config.open('x').write(text);effective=tomllib.loads(text)
    assert effective['system']['device']=='cpu' and effective['system']['float_type']=='fp64' and effective['data']['dataloader']['batch_size']==1 and effective['model']['diffusion_iterations']==2
    hashes[str(template)]=sha(template);hashes[str(graph)]=sha(graph)
    save(dest/'model-provenance.json',dict(epoch=epoch,source_model=str(source),private_copy=str(model),settings='N3 fp64 CPU batch_size=1 float64 magnetic input',structure_count=len(ids),source_hashes=hashes))
    env=os.environ.copy();env.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1',OMP_NUM_THREADS='4',JAX_COMPILATION_CACHE_DIR=str(inputs/'.jax_jit_cache'),JAX_COMPILATION_CACHE_MAX_SIZE='1099511627776')
    cmd=['/share/lws/environments/deeph-xlafix/bin/python',str(ROOT/'control/energy-validation-20261009-v1/infer_local_cache.py'),'infer','--config',str(config),'--receipt',str(dest/'runtime.json')]
    with (dest/'inference.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    runtime=read(dest/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'spectra.py'),label],env=env,check=True)
    assert all(sha(p)==h for p,h in hashes.items())
    save(dest/'data-integrity.json',dict(CPU_only=True,source_hashes_unchanged=True,new_inference_structures=len(ids),source_hashes=hashes))
if __name__=='__main__':main(sys.argv[1])

