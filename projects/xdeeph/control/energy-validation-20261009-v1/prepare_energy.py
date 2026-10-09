import os,sys,json,zipfile,shlex,subprocess,shutil,time,tomllib
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');CONTROL=ROOT/'control/energy-validation-20261009-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation import a3_fp64 as a
from evaluation.spectral_s2 import write_graph
from evaluation.directional_benchmark_inputs import read_npy,npy_bytes,to_cartesian,from_cartesian,tangent_basis,rotate_in_plane
from evaluation.smoothness.infer import config_text
OUT=ROOT/'results/NiBr2/energy-validation-x64in-20261009-v1'
RUNTIME='/share/lws/environments/deeph-xlafix/bin/python'
ANALYSIS=str(CONTROL/'analyze_energy.py')

def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def hash_file(p):return a.file_sha256(p)
def seed(cache,source):
    cache.mkdir(parents=True,exist_ok=True)
    for f in source.glob('*-cache'):
        if not (cache/f.name).exists():
            shutil.copy2(f,cache/f.name)
            (cache/(f.name.removesuffix('-cache')+'-atime')).write_bytes(time.time_ns().to_bytes(8,'little'))

def prepare():
    OUT.mkdir(exist_ok=True)
    rows=a.rows(ROOT/'results/summaries/basis-size-comparison/NiBr2.csv');assert len(rows)==12
    template=a.read(ROOT/'results/NiBr2/se-taylor-v1-fp64/capacity-scan-gaussian-n96/manifest.json')
    source=ROOT/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
    structures=[s['structure_id'] for s in template['structures']];assert structures==['181','256','265','294']
    protected={str(p):hash_file(p) for p in [ROOT/'HANDOFF.md',source,ROOT/'results/summaries/basis-size-comparison/NiBr2.csv']}
    base=a.read(ROOT/'results/NiBr2/physical-scale-fp64-20261009/G96-short/manifest.json')['source']
    records=[{'state_id':f'256__x64-circle-{i:03d}','theta_deg':5*i} for i in range(73)]
    curve=OUT/'inputs/circle/graph/NiBr2-x64-circle.infer-HSwithM.memory.npz'
    with zipfile.ZipFile(source) as z:
        ids=read_npy(z,'__info__:all_structure_id.npy');idx={str(v):i for i,v in enumerate(ids)}
        for sid in structures:assert sid in idx
        origin=read_npy(z,f'{idx["256"]}:magmom.npy').astype(np.float64)
        vectors=to_cartesian(origin);target=base['target_index'];radial,tangent,_=tangent_basis(vectors[target])
        assert np.allclose(tangent,base['tangent_1'],atol=1e-12)
        moments=[]
        for i in range(73):
            moment=origin.copy()
            if i not in (0,72):
                changed=vectors.copy();changed[target]=rotate_in_plane(vectors[target],tangent,i*5)
                moment[target,2:]=from_cartesian(origin,changed)[target,2:]
            assert moment.dtype==np.float64 and np.array_equal(moment[:,1],origin[:,1])
            moments.append(moment)
        assert np.array_equal(moments[0],moments[-1])
        if not curve.exists():write_graph(curve,z,idx['256'],records,moments)
    intermediate=OUT/'inputs/validation-source/graph/NiBr2-validation-source.infer-HSwithM.memory.npz'
    if not intermediate.exists():a.merge_graph(intermediate,[(source,[(idx[s],{'state_id':s}) for s in structures])])
    validation=OUT/'inputs/validation/graph/NiBr2-x64-validation.infer-HSwithM.memory.npz';validation.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(intermediate) as z,zipfile.ZipFile(validation,'w',compression=zipfile.ZIP_STORED) as out:
        for name in z.namelist():
            payload=npy_bytes(read_npy(z,name).astype(np.float64)) if name.endswith(':magmom.npy') else z.read(name)
            out.writestr(name,payload)
    plan={'root':str(OUT),'energy_unit':'原始单位（推断为 eV）','structures':structures,'source':str(source),'circle_graph':str(curve),'validation_graph':str(validation),'records':records,'target':target,'tangent_1':tangent.tolist(),'filling':288,'models':[]}
    for row in rows:
        run=row['run_id'];m=a.read(ROOT/'results/NiBr2/se-taylor-v1-fp64'/run/'manifest.json');model=Path(m['runtime_model'])
        assert model.exists()
        protected[str(Path(row['manifest_path']))]=hash_file(row['manifest_path'])
        for f in model.rglob('*'):
            if f.is_file() and 'states' not in f.parts:protected[str(f)]=hash_file(f)
        split=json.loads(Path(str(Path(m['checkpoint']['model_path']).parent/'dataset_split.json')).read_text())
        assert all(s in split['validate'] and s not in split['train'] and s not in split['test'] for s in structures)
        protected[str(Path(m['checkpoint']['model_path']).parent/'dataset_split.json')]=hash_file(str(Path(m['checkpoint']['model_path']).parent/'dataset_split.json'))
        label=('G' if row['basis_type']=='gaussian' else 'B')+row['absolute_basis_num']+'-'+row['stage']
        jobs={}
        for kind,graph,dataset,gpu in [('circle',curve,'NiBr2-x64-circle',True),('validation',validation,'NiBr2-x64-validation',False)]:
            dest=OUT/kind/run/'job';dest.mkdir(parents=True,exist_ok=True);inputs=dest/'inputs';inputs.mkdir(exist_ok=True)
            if not (inputs/'graph').exists():(inputs/'graph').symlink_to(graph.parent,target_is_directory=True)
            config=config_text('NiBr2',run,'N3',dest/'outputs',model,inputs_dir=inputs,dataset=dataset).replace('float_type = "fp32"','float_type = "fp64"')
            if not gpu:config=config.replace('device = "gpu*1"','device = "cpu"')
            (dest/'config.toml').write_text(config)
            check=subprocess.run([a.DEEPh,'infer','--dry-run',str(dest/'config.toml')],capture_output=True,text=True)
            (dest/'preflight.log').write_text(check.stdout+check.stderr);assert check.returncode==0
            group=('G' if row['basis_type']=='gaussian' else 'B')+row['absolute_basis_num']
            cache=OUT/'shared-jax-cache'/kind/group
            if gpu and group=='G96':seed(cache,ROOT/'results/NiBr2/physical-scale-fp64-20261009/G96-short/jax-cache')
            else:cache.mkdir(parents=True,exist_ok=True)
            command=shlex.join([RUNTIME,str(CONTROL/'infer_local_cache.py'),'infer','--config',str(dest/'config.toml'),'--receipt',str(dest/'runtime.json')])
            if not gpu:command+='\n'+shlex.join([a.PYTHON,ANALYSIS,'validation',run])
            script=a.job_script(dest,'energy-'+kind+'-'+label,command,cache,gpu).read_text()
            script=script.replace('#SBATCH --nodelist=qdd10nb24a10g1', '#SBATCH --exclude=qdd10nb24a[01,03,09,10]g1' if gpu else '#SBATCH --nodelist=qdd10nb24a03g1')
            script=script.replace('#SBATCH --time=01:00:00','#SBATCH --time=04:00:00')
            script=script.replace('export PYTHONPATH=',f'export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776\nexport JAX_COMPILATION_CACHE_DIR={cache}\nexport PYTHONPATH=')
            script=script.replace('export PYTHONPATH="',f'export PYTHONPATH="{CONTROL}/runtime-deps:') if gpu else script.replace('export PYTHONPATH=',f'export PYTHONPATH={CONTROL}/runtime-deps:')
            (dest/'submit.sh').write_text(script)
            jobs[kind]={'directory':str(dest),'script':str(dest/'submit.sh')}
        plan['models'].append({'run_id':run,'label':label,'formal_row':row,'runtime_model':str(model),'jobs':jobs})
    save(CONTROL/'energy-plan.json',plan);save(CONTROL/'protected-energy-sources.json',protected)
    for entry in plan['models']:
        for kind,job in entry['jobs'].items():
            jid=subprocess.check_output(['sbatch','--parsable',job['script']],text=True).strip();job['job_id']=jid
            save(CONTROL/'energy-submission.json',plan);print(entry['label'],kind,jid,flush=True)
    return plan
if __name__=='__main__':prepare()
