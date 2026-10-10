"""New, isolated wide inputs and inference; all retained sources read-only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
import sys,json,csv,importlib.util,itertools,zipfile,shutil,tomllib,fcntl
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');C=R/'control/basis-seeds-followup-20261010-v1';O=R/'results/summaries/basis-seeds-followup-20261010-v1'
sys.path.insert(0,str(R/'code'))
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=module('pilot',R/'control/dtr-seed-variance-20261010-v1/wide.py')
read,save,write,sha=w.read,w.save,w.write,w.sha

def model_plan():
 return read(Path(os.environ.get('BASIS_MODELS_PLAN', str(O/'models-plan.json'))))

def prepare():
 O.mkdir(parents=True,exist_ok=True)
 # Adapt the validated graph builder only for material/graph type and angular steps.
 source=(R/'control/dtr-seed-variance-20261010-v1/wide.py').read_text()
 source=source[:source.index('\ndef prepare():')]
 source=source.replace("OUT = ROOT/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot'",f"OUT = Path('{O}/NiBr2')").replace("DATA = 'CrI3-wide'","DATA = 'NiBr2-wide'").replace("STEPS = [.1,.25,.5]","STEPS = [5.,10.,20.]").replace("graph_fields('HwithM')","graph_fields('HSwithM')").replace("infer-HwithM.memory.npz","infer-HSwithM.memory.npz").replace('len(magnetic)==8','len(magnetic)==9').replace('chord = multiplier*sigma','chord = 2*np.linalg.norm(vectors[atom])*np.sin(np.deg2rad(multiplier)/2)').replace('len(records)==195','len(records)==219')
 (C/'nibr2_full_inputs.py').write_text(source)
 start=source.index('    with zipfile.ZipFile(graph,');end=source.index('    for r in records:',start)
 source=source[:start]+source[end:]
 source=source.replace('exist_ok=False','exist_ok=True').replace('graph_sha256=sha(graph)','graph_sha256=None').replace("graph.stat().st_size",'0')
 (C/'nibr2_inputs.py').write_text(source)
 n=module('ni_inputs',C/'nibr2_inputs.py')
 split=R/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json'
 sids=sorted(np.random.default_rng(20261010).choice(sorted(read(split)['validate']),20,replace=False).tolist())
 graph=R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
 with zipfile.ZipFile(graph) as z:positions={str(v):i for i,v in enumerate(w.npy(z,'__info__:all_structure_id.npy'))}
 infos=[]
 for sid in sids:
  manifest=O/'NiBr2/inputs'/sid/'manifest.json'
  if not manifest.exists():n.build_graph((sid,positions[sid],1.,graph,sids))
  infos.append(read(manifest))
 # Only remove freshly generated, reproducible inputs belonging to this task.
 for info in infos:
  p=Path(info['graph']);assert p.is_relative_to(O/'NiBr2/inputs')
  if p.exists():p.unlink()
 save(O/'NiBr2/protocol.json',dict(protocol='se-taylor-wide-v1',structures=sids,magnetic_atoms=9,azimuths=[0,45,90,135],angular_steps=[5,10,20],states_per_structure=219,scores_per_model=720,precision='N3 fp64 bs=1 float64 magnetic inputs',source_graph=str(graph),source_graph_sha256=sha(graph),split_sha256=sha(split)))
 oldjobs=read(R/'control/reference-bootstrap-multicurve-20261009-v1/job-plan.json');models=[]
 for m in oldjobs:
  if m['material']!='NiBr2':continue
  label=m['label'];seed=int(label.split('seed')[1]) if 'seed' in label else 42;basis,stage=label.split('-')[:2]
  models.append(dict(id='NiBr2-'+label,basis=basis,stage=stage,seed=seed,material='NiBr2',source_model=m['source_model'],kind='best',epoch=None,trajectory='NiBr2-G96-long-seed'+str(seed) if stage=='long' and seed!=42 else None))
 for seed in [43,44]:
  original=next(m for m in models if m['id']==f'NiBr2-G96-long-seed{seed}');src=Path(original['source_model'])
  for p in sorted(src.glob('params/latest.pytree/epoch_*'),key=lambda p:int(p.name.split('_')[1])):
   assert (p/'_CHECKPOINT_METADATA').exists()
   models.append(dict(**{k:v for k,v in original.items() if k not in ['id','kind','epoch']},id=f'NiBr2-G96-long-seed{seed}-epoch{p.name.split("_")[1]}',kind='latest',epoch=int(p.name.split('_')[1])))
 for m in read(C/'training-plan.json'):
  models.append(dict(id=m['name'],basis=m['basis'],stage=m['stage'],seed=m['seed'],material='CrI3',training_directory=str(Path(m['config']).parent),kind='best',epoch=None,trajectory=None,training_job_id=next(j['job_id'] for j in read(C/'training-submission.json') if j['name']==m['name'])))
 save(O/'models-plan.json',models)
 for material in ['NiBr2','CrI3']:
  ss=sids if material=='NiBr2' else read(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures']
  jobs=[]
  for m in models:
   if m['material']!=material:continue
   for sid in ss:
    manifest=(O/'NiBr2/inputs'/sid/'manifest.json') if material=='NiBr2' else R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/inputs'/sid/'manifest.json'
    dest=O/material/'jobs'/m['id']/sid;dest.mkdir(parents=True)
    jobs.append(dict(model=m['id'],seed=m['seed'],structure_id=sid,directory=str(dest),manifest=str(manifest),reuse=False))
  save(O/material/'tasks.json',jobs)
 save(O/'protected-sources.json',{str(R/'HANDOFF.md'):sha(R/'HANDOFF.md'),str(split):sha(split),str(R/'methods/se-taylor-wide-v1/PROTOCOL.md'):sha(R/'methods/se-taylor-wide-v1/PROTOCOL.md')})
 print('READY',len(models),flush=True)

def runtime_model(m):
 dest=O/m['material']/'models'/m['id'];dest.mkdir(parents=True,exist_ok=True)
 with (dest/'prepare.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  receipt=dest/'provenance.json'
  if receipt.exists():return read(receipt)
  if 'training_directory' in m:
   completed=read(Path(m['training_directory'])/'completion.json');assert completed['done']
   src=Path(completed['output'])/'model'
  else:src=Path(m['source_model'])
  paths=list((src/f'params/{m["kind"]}.pytree').glob('epoch_*'))
  epoch=m['epoch'] if m['epoch'] is not None else int(paths[0].name.split('_')[1]);p=src/f'params/{m["kind"]}.pytree/epoch_{epoch}'
  assert p.is_dir() and (p/'_CHECKPOINT_METADATA').exists()
  model=dest/'runtime-model';model.mkdir()
  for f in ['train.toml','variables.json']:shutil.copy2(src/f,model/f)
  target=model/'params/best.pytree'/p.name;target.parent.mkdir(parents=True);shutil.copytree(p,target)
  text=(model/'train.toml').read_text();cfg=tomllib.loads(text);assert cfg['system']['device']=='gpu*1' and cfg['data']['dataloader']['batch_size']==1
  if 'vr_focus_size' not in cfg['model']['advanced']:text=text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n')
  (model/'train.toml').write_text(text)
  hashes={str(f):sha(f) for f in [src/'train.toml',src/'variables.json',*p.rglob('*')] if f.is_file()}
  assert all(sha(target/f.relative_to(p))==hashes[str(f)] for f in p.rglob('*') if f.is_file())
  info=dict(id=m['id'],source=str(src),model=str(model),epoch=epoch,kind=m['kind'],source_hashes=hashes)
  save(receipt,info);return info

def task(material,index):
 models=model_plan();m=next(m for m in models if m['id']==read(O/material/'tasks.json')[index]['model']);info=runtime_model(m)
 # Reuse validated inference/scoring implementation, adapted to material and atom count.
 source=(R/'control/se-taylor-wide-v1/run.py').read_text();start=source.index('def task(index):');end=source.index('\ndef aggregate():');source=source[start:end]
 template=R/f'results/{material}/se-taylor-v1-fp64-x64in/{"capacity-scan-gaussian-n160" if material=="CrI3" else "capacity-scan-gaussian-n96"}/job/config.toml'
 if material=='NiBr2':template=R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml'
 source=source.replace("base=ROOT/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'",f"base=Path('{template}')").replace("('dataset_name = \"CrI3-x64in\"','dataset_name = \"CrI3-wide\"')",f"('dataset_name = \"{material}-x64in\"','dataset_name = \"{material}-wide\"')").replace('len(preds)==195',"len(preds)==len(info['records'])")
 if material=='NiBr2':
  needle="    inputs=scratch/'inputs';inputs.mkdir();"
  insertion="    generator=module('node_inputs',C_NEW/'nibr2_full_inputs.py');generator.OUT=scratch/'generated'\n    stored=read(entry['manifest']);built=generator.build_graph((entry['structure_id'],stored['source_graph_index'],1.,Path(stored['source_graph']),[]))\n    assert built['source_array_hashes']==stored['source_array_hashes'], ('source arrays',built['source_array_hashes'],stored['source_array_hashes'])\n    differences=[(a,b) for a,b in zip(built['records'],stored['records']) if a!=b]\n    if differences:print('INPUT_RECORD_DIFFERENCE',differences[0],flush=True)\n    assert not differences\n    save(job/'generated-input-manifest.json',built)\n    info=built\n"
  source=source.replace(needle,insertion+needle)
 if material=='NiBr2':source=source.replace('dataset_name = \"NiBr2-x64in\"','dataset_name = \"NiBr2-population-x64\"')
 active=[dict(m,model=info['model'],epoch=info['epoch'])]
 # Existing task reads its model plan; bind a reader to the concrete private checkpoint.
 def bound_read(p):return active if Path(p).name=='models-plan.json' else read(p)
 env=dict(module=module,C_NEW=C,ROOT=R,C=R/'control/se-taylor-wide-v1',OUT=O/material,w=w,read=bound_read,save=save,write=write,sha=sha,os=os,Path=Path,itertools=itertools,zipfile=zipfile,np=np,shutil=shutil,tomllib=tomllib,subprocess=__import__('subprocess'),tempfile=__import__('tempfile'))
 (O/material/'new-jax-cache').mkdir(exist_ok=True)
 exec(source,env);env['task'](index)

if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='task':task(sys.argv[2],int(sys.argv[3]))
