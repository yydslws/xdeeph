"""New-task-only scratch lifecycle and lossless canonical matrix storage."""
import sys,argparse,math,os,json,hashlib,shutil,subprocess,tempfile,uuid,platform,zipfile,csv,signal
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');BASE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('STORAGE_SLIM_CACHE',str(BASE.parent/'shared-jax-cache')));CACHE_LIMIT=8*2**30

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.new');t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def write(p,rows):
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fs(p):
 d=json.loads(subprocess.check_output(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
 d['stat_type']=subprocess.check_output(['stat','-f','-c','%T',str(p)],text=True).strip()
 d['free_bytes']=shutil.disk_usage(p).free;return d

def protect(paths):
 return {str(p):sha(p) for p in paths if Path(p).is_file()}
def verify(hashes):
 for p,h in hashes.items():assert sha(p)==h,('source modified',p)

class Task:
 def __init__(self,task_id,destination,peak_bytes=12*2**30,model_id=None,storage_mode=None,storage_models=None,storage_structures=None):
  self.policy=POLICY.copy();self.model_id=model_id or task_id
  if storage_mode is not None:self.policy=dict(mode=storage_mode,models=list(storage_models or []),structures=list(storage_structures or []))
  validate_policy(self.policy)
  self.id=task_id;self.dest=Path(destination).resolve()
  assert self.dest.is_relative_to(BASE),self.dest
  self.dest.mkdir(parents=True,exist_ok=False)
  local=fs('/tmp');share=fs('/share');mem=int(os.environ.get('SLURM_MEM_PER_NODE','0'))*2**20
  local_ok=local['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and local['source']!=share['source'] and local['free_bytes']>peak_bytes+2*2**30
  # tmpfs is rejected: it would share the job's memory budget.
  if not local_ok:raise RuntimeError('Node-local disk insufficient or unsupported; refusing /share raw fallback')
  parent=Path('/tmp')
  parent.mkdir(exist_ok=True)
  self.scratch=Path(tempfile.mkdtemp(prefix='storage-slim-'+os.environ.get('SLURM_JOB_ID','local')+'-',dir=parent)).resolve()
  self.token=uuid.uuid4().hex;(self.scratch/'.owned-task').write_text(self.token)
  self.receipt=dict(task_id=task_id,status='running',scratch=str(self.scratch),filesystem=fs(self.scratch),peak_reserve_bytes=peak_bytes,slurm_mem_bytes=mem,hostname=platform.node(),environment={k:os.environ.get(k) for k in ['SLURM_JOB_ID','SLURM_ARRAY_TASK_ID','JAX_PLATFORMS','JAX_ENABLE_X64']},cache_dir=str(CACHE),cache_limit_bytes=CACHE_LIMIT,raw=[],compact=[],storage_policy=self.policy,model_id=self.model_id)
  self.hashes={};save(self.dest/'receipt.json',self.receipt)
 def __enter__(self):
  self.handlers={}
  def interrupted(signum,frame):raise RuntimeError('task interrupted by signal '+str(signum)+'; preserve scratch')
  for sig in [signal.SIGTERM,signal.SIGINT]:
   self.handlers[sig]=signal.signal(sig,interrupted)
  return self
 def env(self):
  # Reuse read-only existing cache; newly compiled cache stays on task scratch.
  local_cache=self.scratch/'jax-cache';local_cache.mkdir(exist_ok=True)
  self.receipt['effective_cache_dir']=str(local_cache)
  return {**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','JAX_COMPILATION_CACHE_DIR':str(local_cache),'JAX_COMPILATION_CACHE_MAX_SIZE':str(CACHE_LIMIT),'JAX_ENABLE_COMPILATION_CACHE':'true','TMPDIR':str(self.scratch),'TMP':str(self.scratch),'TEMP':str(self.scratch),'PYTHONPYCACHEPREFIX':str(self.scratch/'pycache'),'XDG_CACHE_HOME':str(self.scratch/'cache'),'PYTHONPATH':str(ROOT/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(ROOT/'code')}
 def model(self,source,epoch,mode='best',target_mode=None,ensure_vr_focus=False,preserve_train_config=False):
  source=Path(source);target_mode=target_mode or mode;d=self.scratch/'runtime-model';d.mkdir()
  originals=[]
  for n in ['train.toml','variables.json']:
   originals.append(source/n);shutil.copy2(source/n,d/n)
  for kind in ['params','states']:
   p=source/kind/f'{mode}.pytree'/f'epoch_{epoch}'
   if not p.exists():
    if kind=='params':raise FileNotFoundError(p)
    continue
   out=d/kind/f'{target_mode}.pytree'/p.name;shutil.copytree(p,out)
   originals += [f for f in p.rglob('*') if f.is_file()]
  self.hashes.update(protect(originals))
  for original in originals:
   relative=original.relative_to(source)
   if len(relative.parts)>1 and relative.parts[0] in ['params','states']:
    relative=Path(relative.parts[0],f'{target_mode}.pytree',*relative.parts[2:])
   assert sha(d/relative)==self.hashes[str(original)],('model copy mismatch',str(original))
  text=(d/'train.toml').read_text()
  import tomllib
  if not preserve_train_config and ('NiBr2' in str(source) or ensure_vr_focus) and 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):
   (d/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
  self.receipt['model']=dict(source=str(source),epoch=epoch,mode=mode,runtime=str(d),assembly='copy selected epoch on scratch; source never writable by infer')
  return d
 def infer(self,config,graph,preserve_precision=False,runner=None):
  import tomli_w
  graph=Path(graph);self.hashes.update(protect([graph]))
  inputs=self.scratch/'inputs';inputs.mkdir();(inputs/'graph').symlink_to(graph.parent,target_is_directory=True);(inputs/'.jax_jit_cache').mkdir()
  config['system']['device']='cpu'
  if not preserve_precision:config['system']['float_type']='fp64'
  config['data'].update(inputs_dir=str(inputs),outputs_dir=str(self.scratch/'outputs'));config['data']['graph']['dataset_name']=graph.name.split('.infer-')[0]
  if not preserve_precision:assert config['data']['dataloader']['batch_size']==1
  cp=self.scratch/'config.toml';cp.write_text(tomli_w.dumps(config));self.receipt['configuration']=config;self.receipt['graph']=dict(path=str(graph),sha256=sha(graph),size=graph.stat().st_size)
  with (self.scratch/'inference.log').open('x') as f:
   command=runner(cp) if runner else ['/share/lws/environments/deeph-xlafix/bin/python',str(ROOT/'control/se-taylor-wide-v1/infer_compressed.py'),'infer','--config',str(cp),'--receipt',str(self.scratch/'runtime.json')]
   env=self.env()
   if preserve_precision:env['JAX_ENABLE_X64']='1' if config['system']['float_type']=='fp64' else '0'
   subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  runtime=json.loads((self.scratch/'runtime.json').read_text());assert bool(runtime['jax_enable_x64'])==(config['system']['float_type']=='fp64') and all('cpu' in d.lower() for d in runtime['devices'])
  runtime['controller_python']=platform.python_version();runtime['controller_numpy']=np.__version__;runtime['uname']=platform.platform();runtime['cache_max_size_requested']=CACHE_LIMIT
  self.receipt['runtime']=runtime
  self.receipt['inference_log']=(self.scratch/'inference.log').read_text()
  paths=list((self.scratch/'outputs').rglob('*.h5'))
  self.receipt['raw']=[dict(path=str(p),state_id=p.parent.name,name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in paths]
  pred={p.parent.name:p for p in paths if p.name=='hamiltonian_pred.h5'};assert len(pred)==sum(p.name=='hamiltonian_pred.h5' for p in paths)
  return pred
 def compact(self,graph,records,sid,pred,graph_indices=None,allow_complex64=False):
  if not self.selected('compact',sid):return None
  from evaluation.smoothness.score import npy,partitions,masked,unpack
  ids=graph_indices or {r['state_id']:i for i,r in enumerate(records)}
  selected=[r for r in records if r.get('source_id',r.get('structure_id',sid))==sid]
  assert selected
  i=ids[selected[0]['state_id']]
  with zipfile.ZipFile(graph) as z:
   geom={k:npy(z,f'{i}:{k}.npy') for k in ['edge_index','edge_attr','edge_key','shape_mask','mask','pos','lattice','x']}
   magmoms=np.stack([npy(z,f'{ids[r["state_id"]]}:magmom.npy') for r in selected])
  shape=geom['shape_mask'];valid=shape&geom['mask'];can=partitions(geom['edge_index'],geom['edge_attr'],geom['edge_key'])['full_canonical']
  flat=np.flatnonzero(valid.ravel() & np.repeat(can,shape.shape[1]))
  data=np.stack([masked(unpack(pred[r['state_id']],shape,geom['edge_key']),valid,can) for r in selected])
  original_dtype=str(data.dtype)
  if allow_complex64 and data.dtype==np.complex64:data=data.astype(np.complex128)
  assert data.dtype==np.complex128 and np.isfinite(data).all()
  p=self.dest/'compact'/f'{sid}.npz';p.parent.mkdir(exist_ok=True)
  np.savez_compressed(p,format_version=np.array(1),prediction_original_dtype=np.array(original_dtype),structure_id=np.array(sid),state_id=np.array([r['state_id'] for r in selected]),records_json=np.array(json.dumps(selected,ensure_ascii=False)),layout_flat_index=flat,element_edge_index=flat//shape.shape[1],element_slot_index=flat%shape.shape[1],canonical=can,magmom=magmoms,data=data,**geom)
  with np.load(p,allow_pickle=False) as a:assert np.array_equal(a['data'],data)
  self.receipt['compact'].append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,structure_id=sid,states=len(selected),raw_prediction_bytes=sum(pred[r['state_id']].stat().st_size for r in selected),elements_per_state=data.shape[1]))
  return p
 def selected(self,mode,sid):
  return self.policy['mode']==mode and self.model_id in self.policy['models'] and str(sid) in self.policy['structures']
 def audit(self,sid,reason='explicit submitter selection'):
  if not self.selected('audit',sid):return
  self.receipt['audit_structure']=sid;self.receipt['audit_selection']=reason
  files=[]
  for p in (self.scratch/'outputs').rglob('*.h5'):
   state=p.parent.name
   if state==sid or state.startswith(sid+'__'):
    target=self.dest/'audit-raw'/p.relative_to(self.scratch/'outputs');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);assert sha(target)==sha(p);files.append(str(target))
  assert files,'Selected audit structure has no raw files'
  self.receipt['audit_files']=[dict(path=p,bytes=Path(p).stat().st_size,sha256=sha(p)) for p in files]
 def finish(self):
  verify(self.hashes);self.receipt['source_hashes']=self.hashes
  stats=[p for p in self.dest.rglob('*') if p.is_file() and not p.is_relative_to(self.dest/'compact') and not p.is_relative_to(self.dest/'audit-raw') and (p.suffix in {'.csv','.npz','.npy'} or p.suffix=='.json' and p.name!='receipt.json' or p.parent.name=='structures')]
  assert stats,'No statistical result: refuse cleanup'
  for p in stats:validate_statistics(p)
  self.receipt['statistics']=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in stats]
  for item in self.receipt['compact']+self.receipt.get('audit_files',[]):
   p=Path(item['path']);assert p.stat().st_size==item['bytes']>0 and sha(p)==item['sha256']
  assert self.receipt.get('model') and self.receipt.get('configuration') and self.receipt.get('manifest') and self.receipt.get('graph') and self.receipt.get('runtime') and self.receipt['raw'],'Incomplete receipt: refuse cleanup'
  for item in self.receipt['raw']:assert item['bytes']>0 and len(item['sha256'])==64
  # Require every requested structure present in this task to have its selected archive.
  present={str(r.get('source_id',r.get('structure_id',r['state_id']))) for r in self.receipt['manifest']['records']}
  for sid in present:
   if self.selected('compact',sid):assert any(x['structure_id']==sid for x in self.receipt['compact'])
   if self.selected('audit',sid):assert self.receipt.get('audit_structure')==sid and self.receipt.get('audit_files')
  assert self.scratch.is_dir() and not self.scratch.is_symlink()
  assert (self.scratch/'.owned-task').read_text()==self.token
  # No directory symlink is traversed. Internal links can point to protected data.
  for directory,ds,files in os.walk(self.scratch,followlinks=False):
   for n in ds+files:
    p=Path(directory,n);assert p.is_relative_to(self.scratch)
    if not p.is_symlink():assert p.resolve().is_relative_to(self.scratch)
  assert shutil.rmtree.avoids_symlink_attacks
  if (self.scratch/'inference.log').exists():self.receipt['inference_log']=(self.scratch/'inference.log').read_text()
  self.receipt.update(status='statistics_and_archives_verified',source_unchanged=True)
  save(self.dest/'receipt.json',self.receipt)
  shutil.rmtree(self.scratch)
  self.receipt.update(status='done',scratch_deleted=not self.scratch.exists());save(self.dest/'receipt.json',self.receipt)
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err) if err else 'finish not called')
   self.receipt['source_hashes']=self.hashes
   if self.scratch.exists():
    self.receipt['raw']=[dict(path=str(p),state_id=p.parent.name,name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in (self.scratch/'outputs').rglob('*.h5')]
   if self.scratch.exists():
    failed=BASE/'failed'/self.id;failed.parent.mkdir(exist_ok=True)
    if failed.exists():failed=failed.with_name(failed.name+'-'+self.token)
    try:
     # Copy to persistent storage and KEEP local original on failure; no failed raw deletion.
     shutil.copytree(self.scratch,failed,symlinks=True)
     # Relink internal scratch links to the persisted counterpart, preserving external links.
     for directory,ds,files in os.walk(failed,followlinks=False):
      for n in ds+files:
       q=Path(directory,n)
       if q.is_symlink():
        original=self.scratch/q.relative_to(failed);target=original.resolve()
        if target.is_relative_to(self.scratch):
         relocated=failed/target.relative_to(self.scratch)
         replacement=q.with_name(q.name+'.relocated-link');replacement.symlink_to(relocated,target_is_directory=target.is_dir());replacement.replace(q)
     self.receipt['failed_copy']=str(failed)
    except Exception as copy_error:self.receipt['failed_copy_error']=repr(copy_error)
   save(self.dest/'receipt.json',self.receipt)
  return False


def audit_sid(material,available,model=None):
 # No automatic audit selection. Entry loops call audit only for an explicit structure.
 return next((s for s in POLICY['structures'] if s in available),None),'explicit submitter selection'

def validate_statistics(path):
 assert path.stat().st_size>0,('empty statistics',str(path))
 def finite(v):
  if isinstance(v,dict):
   for x in v.values():finite(x)
  elif isinstance(v,(list,tuple)):
   for x in v:finite(x)
  elif isinstance(v,(int,float)) and not isinstance(v,bool):assert math.isfinite(v),('nonfinite',str(path))
 if path.suffix=='.csv':
  rows=list(csv.DictReader(path.open()));assert rows,('empty CSV',str(path))
  for row in rows:
   for v in row.values():
    try:n=float(v)
    except (ValueError,TypeError):continue
    assert math.isfinite(n),('nonfinite CSV',str(path))
 elif path.suffix=='.json':finite(json.loads(path.read_text()))
 elif path.suffix in {'.npz','.npy'}:
  a=np.load(path,allow_pickle=False)
  arrays=[a[k] for k in a.files] if isinstance(a,np.lib.npyio.NpzFile) else [a]
  for x in arrays:
   if np.issubdtype(x.dtype,np.number):assert x.size and np.isfinite(x).all()
  if hasattr(a,'close'):a.close()

POLICY=dict(mode='stats-only',models=[],structures=[])
def storage_args(args=None):
 parser=argparse.ArgumentParser(add_help=False)
 parser.add_argument('--storage-mode',choices=['stats-only','compact','audit'],default='stats-only')
 parser.add_argument('--storage-models',nargs='+',default=[])
 parser.add_argument('--storage-structures',nargs='+',default=[])
 parser.add_argument('--confirm-over-20gib',action='store_true')
 ns,remaining=parser.parse_known_args(sys.argv[1:] if args is None else args)
 for v in ns.storage_models+ns.storage_structures:
  if v.lower() in {'all','全部'} or any(c in v for c in '*?[]'):parser.error('Explicit model and structure IDs required; wildcards forbidden')
 if ns.storage_mode!='stats-only' and (not ns.storage_models or not ns.storage_structures):parser.error('compact/audit require both explicit model and structure lists')
 if ns.storage_mode=='stats-only' and (ns.storage_models or ns.storage_structures):parser.error('stats-only does not accept archive selections')
 if ns.storage_mode=='audit' and (len(ns.storage_models)!=1 or len(ns.storage_structures)!=1):parser.error('audit requires exactly one model and one structure per experiment')
 POLICY.update(mode=ns.storage_mode,models=ns.storage_models,structures=ns.storage_structures)
 if args is None:sys.argv[1:]=remaining
 return ns,remaining


def validate_policy(policy):
 assert policy['mode'] in {'stats-only','compact','audit'}
 for v in policy['models']+policy['structures']:
  assert isinstance(v,str) and v and v.lower() not in {'all','全部'} and not any(c in v for c in '*?[]'),'Explicit IDs required'
 if policy['mode']=='stats-only':assert not policy['models'] and not policy['structures']
 else:assert policy['models'] and policy['structures']
 if policy['mode']=='audit':assert len(policy['models'])==len(policy['structures'])==1
