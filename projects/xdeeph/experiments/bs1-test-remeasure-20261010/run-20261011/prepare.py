from pathlib import Path
import sys,json,tomllib,zipfile,io,re,hashlib,shutil,os
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.fp64_noise_validation import merge_graph
from evaluation.smoothness.infer import config_text
from common.paths import checkpoint_binding

def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not (OUT/'manifest.json').exists()
 registry=json.loads((ROOT/'control/mappings/models.json').read_text())
 controls=[(p,json.loads(p.read_text())) for p in (ROOT/'control/runs').glob('*/*.json')]
 selected=[(k,v) for k,v in registry['models'].items() if v.get('batch_size',1)!=1 or (v['material'],v['run_id']) in [('CrI3','wide-blocks-5-long'),('NiBr2','wide-lr-2p5e-4-long')]]
 models=[];profiles={};protected={};estimate=0
 for key,v in selected:
  mat=v['material'];model=Path(v['model_path']);identity=key.split('/',1)[1];binding=checkpoint_binding(mat,identity)
  assert binding['model_path']==str(model)
  train=tomllib.loads((model/'train.toml').read_text());bs=int(train['data']['dataloader']['batch_size']);assert train['system']['float_type']=='fp32'
  split=json.loads(Path(v['split_path']).read_text());sids=list(map(str,split['test']));assert len(sids)==len(set(sids)) and len(sids)>0
  log=Path(v['mae_source']).read_text();tests=re.findall(r'Use-Best-Epoch\s+(\d+).*?Test-(?:Loss|MAE)\s+([\deE.+-]+)',log);assert tests
  epoch,mae=tests[-1];assert int(epoch)==int(binding['checkpoint_epoch'])
  matches=[(str(p),c.get('batch_size')) for p,c in controls if c.get('training',{}).get('checkpoint_identity')==key or c.get('training',{}).get('checkpoint_path')==str(model)]
  if not matches and not identity.startswith('historical-'):
   matches=[(str(p),c.get('batch_size')) for p,c in controls if c.get('material')==mat and c.get('run_id')==v['run_id']]
  for p in list(model.rglob('*'))+[Path(v['split_path']),Path(v['mae_source'])]:
   if p.is_file():protected[str(p)]=sha(p)
  source=ROOT/'code'/mat/'graph'/f'{mat}-mag.train-{"HwithM" if mat=="CrI3" else "HSwithM"}.memory.npz'
  profile=mat+'-'+hashlib.sha256(json.dumps(sids).encode()).hexdigest()[:12]
  if profile not in profiles:
   with zipfile.ZipFile(source) as z:
    ids=[str(x) for x in np.load(io.BytesIO(z.read('__info__:all_structure_id.npy')),allow_pickle=True)];index={s:i for i,s in enumerate(ids)}
    assert all(s in index for s in sids)
    rows=[{'state_id':s,'source_id':s,'source_index':index[s]} for s in sids]
    nodes=[int(np.load(io.BytesIO(z.read(f'{index[s]}:x.npy'))).size) for s in sids]
    size=sum(i.file_size for i in z.infolist() if i.filename.split(':')[0].isdigit() and int(i.filename.split(':')[0]) in {index[s] for s in sids})
    labelsize=sum(z.getinfo(f'{index[s]}:label.npy').file_size for s in sids)
   profiles[profile]={'source':str(source),'records':rows,'node_counts':nodes,'estimated_graph_bytes':size,'label_bytes':labelsize}
   estimate+=size
  estimate+=profiles[profile]['label_bytes']*(1 if bs==1 else 2)*2 # conservative HDF5 overhead/output allowance
  models.append({'key':key,'identity':identity,'material':mat,'name':model.parent.name,'model_path':str(model),'registry_bs':v['batch_size'],'train_bs':bs,'control_matches':matches,'batch_disagreement':any(x!=bs for _,x in matches) or v['batch_size']!=bs,'checkpoint_epoch':int(epoch),'log_test_mae':float(mae),'profile':profile,'calibration':bs==1})
 # Include private NiBr2 compatibility copies and 30 GiB compilation/runtime headroom.
 estimate+=sum(sum(p.stat().st_size for p in Path(m['model_path']).rglob('*') if p.is_file()) for m in models if m['material']=='NiBr2')+30*1024**3
 free=shutil.disk_usage('/share').free
 save(OUT/'space-check.json',{'available_bytes':free,'estimated_required_bytes':estimate,'estimate_includes':'all graphs, two full H predictions per target, NiBr2 model copies, 30 GiB cache/runtime allowance'})
 save(OUT/'sha256-before.json',protected)
 save(OUT/'inventory.json',models)
 if estimate>free:raise RuntimeError(f'Insufficient space: require {estimate}, available {free}')
 for profile,p in profiles.items():
  dataset='test-remeasure-'+profile;graph=OUT/'inputs'/profile/'graph'/f'{dataset}.infer-{"HwithM" if profile.startswith("CrI3") else "HSwithM"}.memory.npz'
  existing=json.loads((OUT.parent/'manifest.json').read_text())['profiles'][profile];graph=Path(existing['graph']);assert graph.is_file();p.update(graph=str(graph),dataset=existing['dataset'])
 jobs=[]
 for m in models:
  model=Path(m['model_path'])
  original=tomllib.loads((model/'train.toml').read_text());adv=original['model']['advanced'];additions={}
  if 'basis_rmax' not in adv:
   assert 'gaussian_basis_rmax' in adv
   additions.update(basis_rmax=adv['gaussian_basis_rmax'],basis_type='gaussian',basis_num=0)
  if m['material']=='NiBr2' and 'vr_focus_size' not in adv:additions['vr_focus_size']=256
  if additions:
   dest=OUT/'runtime-models'/m['material']/m['name']/'model';shutil.copytree(model,dest)
   c=dest/'train.toml';lines=''.join(k+' = '+json.dumps(v)+'\n' for k,v in additions.items());c.write_text(c.read_text().replace('[model.advanced]\n','[model.advanced]\n'+lines,1))
   expected=json.loads(json.dumps(original));expected['model']['advanced'].update(additions);assert tomllib.loads(c.read_text())==expected
   for pth in model.rglob('*'):
    if pth.is_file() and pth.name!='train.toml':assert sha(pth)==sha(dest/pth.relative_to(model))
   m['private_adapter']={'source':str(model),'copy':str(dest),'additions':additions,'payloads_unchanged':True};model=dest
  for bs in sorted(set([1,m['train_bs']])):
   name=m['material']+'--'+m['name']+f'--bs{bs}';d=OUT/'jobs'/name;d.mkdir(parents=True)
   p=profiles[m['profile']]
   conf=config_text(m['material'],m['identity'],'test',d/'outputs',model,inputs_dir=Path(p['graph']).parent.parent,dataset=p['dataset']).replace('batch_size = 1',f'batch_size = {bs}')
   (d/'config.toml').write_text(conf)
   job={'name':name,'model_key':m['key'],'directory':str(d),'bs':bs,'profile':m['profile'],'calibration':m['calibration'],'expected_batches':[list(range(i,min(i+bs,len(p['records'])))) for i in range(0,len(p['records']),bs)]}
   save(d/'job.json',job);jobs.append(job)
   script=f'''#!/bin/bash
#SBATCH --job-name=bs1-test-{m['material']}-b{bs}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output={d}/slurm-%j.out
#SBATCH --error={d}/slurm-%j.err
set -euo pipefail
export TMPDIR={d}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR={d}/jax-cache
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH={ROOT}/tmp/smoke-g128-xlafix-20261005/runtime:{ROOT}/code
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=0
unset JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python {OUT}/infer.py {d} > {d}/inference.log 2>&1
'''
   (d/'submit.sh').write_text(script)
 save(OUT/'manifest.json',{'models':models,'profiles':profiles,'jobs':jobs,'calibration_relative_tolerance':0.01})
 print(json.dumps({'targets':sum(not m['calibration'] for m in models),'calibrations':2,'jobs':len(jobs),'estimated_GiB':estimate/1024**3,'free_GiB':free/1024**3,'disagreements':[m['key'] for m in models if m['batch_disagreement']],'missing_controls':[m['key'] for m in models if not m['control_matches']]}))
if __name__=='__main__':main()
