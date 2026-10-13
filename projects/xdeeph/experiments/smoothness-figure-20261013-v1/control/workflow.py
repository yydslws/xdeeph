import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,io,zipfile,tomllib,importlib.util,shutil,time,fcntl,tempfile,uuid,threading,subprocess,socket
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parent.parent;C=E/'control'
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import storage_slim as st
st.BASE=E
from evaluation.smoothness.inputs import graph_fields,npy,npy_bytes
from evaluation.directional_benchmark_inputs import to_cartesian,from_cartesian
load=lambda p:json.loads(Path(p).read_text())
save=st.save
rows=lambda p:list(csv.DictReader(Path(p).open()))
def write(p,rr):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def prepare():
 assert not (C/'models.json').exists()
 models=load(R/'experiments/cri3-wide-degrees-20261012-v1/models-plan.json')
 cr={r['model']:r for r in rows(R/'results/summaries/basis-seeds-followup-20261010-v1/CrI3/comparison/all-models.csv')}
 for m in models:m.update(material='CrI3',validation_mae=float(cr[m['id']]['validation_mae']),mae_source=cr[m['id']]['mae_source'])
 ni=rows(R/'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report/all-wide-models.csv')
 for r in ni:
  if '-epoch' in r['model']:continue
  p=load(R/'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/models'/r['model']/'provenance.json')
  source=Path(p['source']);ep=p['epoch'];mp=source/f'params/best.pytree/epoch_{ep}/metrics/metrics'
  mae=float(mp.read_text())
  models.append(dict(id=r['model'],basis=r['basis'],stage=r['stage'],seed=int(r['seed']),material='NiBr2',source=str(source),epoch=ep,kind='best',validation_mae=mae,mae_source=str(mp)))
 assert len(models)==52
 definitions={};protected={R/'HANDOFF.md'}
 for mat,sid in [('CrI3','10_9'),('NiBr2','111')]:
  manifest=R/f'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/inputs/{sid}/manifest.json' if mat=='CrI3' else R/f'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/inputs/{sid}/manifest.json'
  info=load(manifest);source=Path(info['source_graph']);split=R/f'checkpoints/{mat}/capacity-scan-gaussian-n96/dataset_split.json';train=set(map(str,load(split)['train']));protected.update([source,split,manifest])
  with zipfile.ZipFile(source) as z:
   base=npy(z,f'{info["source_graph_index"]}:magmom.npy').astype(np.float64);x=npy(z,f'{info["source_graph_index"]}:x.npy');a=npy(z,f'{info["source_graph_index"]}:lattice.npy').reshape(3,3)[0]
   atom=int(info['magnetic_atoms'][0]);element=int(x[atom]);v=to_cartesian(base)[atom];rad=v/np.linalg.norm(v);tan=a-np.dot(a,rad)*rad
   if np.linalg.norm(tan)<1e-8:raise RuntimeError('lattice a parallel to moment; explicit plane needed')
   tan/=np.linalg.norm(tan);values=[]
   for i,s in enumerate(npy(z,'__info__:all_structure_id.npy')):
    if str(s) in train:
     m=npy(z,f'{i}:magmom.npy');el=npy(z,f'{i}:x.npy');values.extend(m[el==element,1].tolist())
   orbital=npy(z,'__info__:elements_orbital_map.npy') if False else None
   # Element orbital metadata is an existing pickled dictionary, read only.
   mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
  assert values and min(values)>0
  definitions[mat]=dict(material=mat,structure_id=sid,target_atom_0based=atom,element_Z=element,source_graph=str(source),source_graph_index=info['source_graph_index'],split=str(split),train_structures=len(train),train_moments=len(values),training_min_muB=float(min(values)),training_max_muB=float(max(values)),scan_min_muB=.8*min(values),scan_max_muB=1.2*max(values),base_magmom=base.tolist(),original_cartesian_muB=v.tolist(),plane_radial_unit=rad.tolist(),plane_tangent_unit=tan.tolist(),lattice_a=a.tolist(),plane='原始磁矩单位方向 u 与晶格 a 轴垂直于 u 的归一化分量 t 张成的大圆；m(θ)=|m|[u cosθ+t sinθ]',direction_points=360,magnitude_points=121,magmom_columns=['magnetic flag','magnitude muB','polar theta degrees','azimuth phi degrees'],orbital_map={str(k):v for k,v in mapping.items()})
 for m in models:
  src=Path(m['source']);cfg=tomllib.loads((src/'train.toml').read_text());assert cfg['data']['dataloader']['batch_size']==1
  m['diffusion_iterations']=cfg['model']['advanced']['diffusion_iterations'];protected.update([src/'train.toml',src/'variables.json',Path(m['mae_source'])])
  for kind in ['params','states']:protected.update(p for p in (src/f'{kind}/best.pytree/epoch_{m["epoch"]}').rglob('*') if p.is_file())
 save(C/'models.json',models);write(C/'models.csv',[{k:v for k,v in m.items() if k!='old_DTR'} for m in models]);save(C/'scan-definition.json',definitions)
 save(E/'preservation-check.json',dict(start={str(p):st.sha(p) for p in sorted(protected)},end=None,unchanged=None))
 pairs={}
 for mat in definitions:
  pairs[mat]={}
  for stage in ['short','long']:
   group=[m for m in models if m['material']==mat and m['stage']==stage and m['seed']==42]
   g,b=min(((g,b) for g in group if g['basis'].startswith('G') for b in group if b['basis'].startswith('B')),key=lambda p:abs(p[0]['validation_mae']-p[1]['validation_mae']))
   pairs[mat][stage]=[g['id'],b['id']]
 save(C/'matched-models.json',pairs)
 estimate=dict(limit_bytes=20*2**30,share_upper_bytes=2*2**30,onsite_npz_upper_bytes=52*481*(28*28*16+4096),statistics_and_figures_reserve_bytes=512*2**20,logs_receipts_code_reserve_bytes=1024*2**20,full_H_share_bytes=0,local_initial_reserve_bytes=4*2**30,chunk_points=30,policy='CPU 4 cores 16G; no concurrency cap; disk reservations, not task throttle; pilot measured local peak scaled to 30 points then +50%')
 save(C/'space-estimate.json',estimate);print(json.dumps(definitions,ensure_ascii=False,indent=2));print('SHARE UPPER GiB',estimate['share_upper_bytes']/2**30,flush=True)
 assert estimate['share_upper_bytes']<=20*2**30
 save(C/'jobs-before.json',dict(squeue=subprocess.check_output(['squeue','-u','lws','-o','%i %j %T %N'],text=True)))

def graph_build(mat,points,scratch):
 d=load(C/'scan-definition.json')[mat];source=Path(d['source_graph']);base=np.array(d['base_magmom']);atom=d['target_atom_0based'];fields=graph_fields('HwithM' if mat=='CrI3' else 'HSwithM')
 with zipfile.ZipFile(source) as z:
  arrays={f:npy(z,f'{d["source_graph_index"]}:{f}.npy') for f in fields}
  metadata={i.filename:z.read(i) for i in z.infolist() if not i.filename.split(':',1)[0].isdigit() and i.filename not in ['__num_graphs__.npy','__info__:all_structure_id.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:structure_num.npy','__info__:dataset_name.npy']}
 dataset=mat+'-smoothness';g=scratch/'generated/graph'/f'{dataset}.infer-{"HwithM" if mat=="CrI3" else "HSwithM"}.memory.npz';g.parent.mkdir(parents=True)
 rr=[];mom=[]
 for kind,index,value in points:
  m=base.copy()
  if kind=='direction' and value!=0:
   v=base[atom,1]*(np.array(d['plane_radial_unit'])*np.cos(np.deg2rad(value))+np.array(d['plane_tangent_unit'])*np.sin(np.deg2rad(value)))
   vv=to_cartesian(base);vv[atom]=v;m[atom,2:]=from_cartesian(base,vv)[atom,2:]
  elif kind=='magnitude':m[atom,1]=value
  rr.append(dict(state_id=f'{d["structure_id"]}__{kind}-{index:03}',kind=kind,index=index,value=float(value),source_id=d['structure_id']));mom.append(m)
 with zipfile.ZipFile(g,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for n,v in metadata.items():z.writestr(n,v)
  meta={'__num_graphs__':np.array(len(rr)),'__info__:dataset_name':np.array(dataset),'__info__:all_structure_id':np.array([r['state_id'] for r in rr]),'__info__:node_num_list':np.full(len(rr),len(arrays['x'])),'__info__:edge_num_list':np.full(len(rr),arrays['edge_index'].shape[1]),'__info__:structure_num':np.array(len(rr))}
  for k,v in meta.items():z.writestr(k+'.npy',npy_bytes(v))
  for i,r in enumerate(rr):
   for f in fields:z.writestr(f'{i}:{f}.npy',npy_bytes(np.array(r['state_id']) if f=='structure_id' else mom[i] if f=='magmom' else arrays[f]))
 with zipfile.ZipFile(g) as z:
  for i,r in enumerate(rr):
   for f in fields:
    a=npy(z,f'{i}:{f}.npy')
    if f=='structure_id':continue
    if f=='magmom':
     assert a.dtype==np.float64 and np.array_equal(np.delete(a,atom,0),np.delete(base,atom,0)) and np.array_equal(a,mom[i]);assert a[atom,0]==base[atom,0]
     if r['kind'] in ['direct','direction']:assert a[atom,1]==base[atom,1]
     if r['kind'] in ['direct','magnitude']:assert np.array_equal(a[:,2:],base[:,2:])
    else:assert np.array_equal(a,arrays[f]),f
 return g,rr

class Task(st.Task):
 def __init__(self,task_id,dest,peak):
  registry=Path('/tmp/xdeeph-smoothness-20261013-v1');registry.mkdir(exist_ok=True)
  self.reservation=registry/(os.environ['SLURM_JOB_ID']+'.json');self.lockfile=registry/'lock'
  while True:
   with self.lockfile.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    reserved=0
    for p in registry.glob('*.json'):
     r=load(p)
     # A reservation expires only if its owning process is no longer alive on this node.
     try:
      if r['pid']==-1:reserved+=r['bytes'];continue
      os.kill(r['pid'],0);reserved+=r['bytes']
     except ProcessLookupError:pass
    local=st.fs('/tmp');share=st.fs('/share');assert local['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and local['source']!=share['source']
    if local['free_bytes']-reserved>=peak+2*2**30:
     save(self.reservation,dict(pid=os.getpid(),job=os.environ['SLURM_JOB_ID'],bytes=peak,node=socket.gethostname(),time=time.time()));break
   print('WAIT_LOCAL_SPACE',peak,flush=True);time.sleep(90)
  super().__init__(task_id,dest,peak_bytes=peak,storage_mode='stats-only')
 def __exit__(self,typ,err,tb):
  import signal
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err) if err else 'finish not called',local_scratch_preserved=True,source_hashes=self.hashes)
   save(self.dest/'receipt.json',self.receipt)
   # Failed task reserves its actual retained disk, rather than forgetting preserved local data.
   actual=sum(p.stat().st_size for p in self.scratch.rglob('*') if p.is_file() and not p.is_symlink())
   save(self.reservation,dict(pid=-1,job=os.environ['SLURM_JOB_ID'],bytes=actual,node=socket.gethostname(),retained_failed_scratch=str(self.scratch),time=time.time()))
  elif self.reservation.exists():self.reservation.unlink()
  return False

def run(index,pilot=False):
 models=load(C/'models.json');m=next(m for m in models if m['id']=='CrI3-G96-short-seed42') if pilot else models[load(C/'tasks.json')[index]['model_index']]
 d=load(C/'scan-definition.json')[m['material']]
 if pilot:points=[('direct',0,0),('direction',0,0),('direction',1,1),('direction',90,90),('magnitude',0,d['scan_min_muB']),('magnitude',120,d['scan_max_muB'])];dest=E/'pilot'
 else:
  entry=load(C/'tasks.json')[index];points=entry['points'];dest=E/'tasks'/f'{index:04d}'
 estimate=load(C/'space-estimate.json');peak=estimate.get('local_reserve_bytes',estimate['local_initial_reserve_bytes'])
 with Task('pilot' if pilot else str(index),dest,peak) as t:
  t.hashes.update(st.protect([R/'HANDOFF.md',d['source_graph'],d['split']]))
  stop=threading.Event();measure={'peak_bytes':0}
  def monitor():
   while not stop.is_set():
    total=0
    for p in t.scratch.rglob('*'):
     try:
      if p.is_file() and not p.is_symlink():total+=p.stat().st_size
     except FileNotFoundError:pass # runtime temporary probe files can disappear during enumeration
    measure['peak_bytes']=max(measure['peak_bytes'],total);stop.wait(1)
  th=threading.Thread(target=monitor,daemon=True);th.start()
  try:
   graph,rr=graph_build(m['material'],points,t.scratch);model=t.model(m['source'],m['epoch'],ensure_vr_focus=True)
   cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=m['diffusion_iterations']);cfg['system']['random_seed']=m['seed'];cfg['data']['graph']['graph_type']='HwithM' if m['material']=='CrI3' else 'HSwithM'
   pred=t.infer(cfg,graph);assert set(pred)=={r['state_id'] for r in rr}
   import h5py
   blocks=[]
   for point_number,r in enumerate(rr):
    with h5py.File(pred[r['state_id']],'r') as h:
     pairs=h['atom_pairs'][:];sel=np.flatnonzero((pairs[:,:3]==0).all(1)&(pairs[:,3]==d['target_atom_0based'])&(pairs[:,4]==d['target_atom_0based']));assert len(sel)==1
     edge=int(sel[0]);a,b=h['chunk_boundaries'][edge:edge+2];block=np.asarray(h['entries'][int(a):int(b)]).reshape(tuple(h['chunk_shapes'][edge]));assert block.dtype==np.complex128 and block.shape[0]==block.shape[1] and np.isfinite(block).all();blocks.append(block)
    with zipfile.ZipFile(graph) as input_zip: point_magmom=npy(input_zip,f'{point_number}:magmom.npy')
    p=dest/(r['state_id']+'.npz');np.savez_compressed(p,onsite=block,kind=np.array(r['kind']),index=np.array(r['index']),value=np.array(r['value']),magmom=point_magmom,unit=np.array('meV'))
    with np.load(p) as z:assert np.array_equal(z['onsite'],block)
   save(dest/'completion.json',dict(done=True,model=m['id'],points=len(rr),input_readback_passed=True,full_onsite_shape=list(blocks[0].shape),local_peak_bytes=measure['peak_bytes']))
   if pilot:
    error=float(np.max(np.abs(blocks[0]-blocks[1])));save(C/'pilot-check.json',dict(passed=error<=1e-10,zero_vs_direct_max_abs_native=error,tolerance=1e-10,input_readback_passed=True,checked_points=rr));assert error<=1e-10
    # Scale observed complete pilot disk peak to chunk size, plus 50%; include Ni's larger historical raw size.
    estimate['pilot_measured_peak_bytes']=measure['peak_bytes'];estimate['local_reserve_bytes']=int(np.ceil(max(estimate['local_initial_reserve_bytes'],measure['peak_bytes']*30/len(points)*1.15)*1.5));save(C/'space-estimate.json',estimate)
   stop.set();th.join();t.receipt['manifest']=dict(records=rr);t.receipt['measured_local_peak_bytes']=measure['peak_bytes'];t.finish()
  finally:stop.set();th.join()

def script(name,command,node=None,dependency=None):
 p=C/(name+'.sh');p.write_text(f'#!/bin/bash\n#SBATCH --job-name=smoothness-{name}\n#SBATCH --partition=gpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=24:00:00\n#SBATCH --output={C}/{name}-%j.out\n#SBATCH --error={C}/{name}-%j.err\n'+(f'#SBATCH --nodelist={node}\n' if node else '')+'set -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg\n'+command+'\n');p.chmod(0o755)
 args=['sbatch','--parsable',f'--output={C}/{name}-%j.out',f'--error={C}/{name}-%j.err']+([f'--dependency=afterok:{dependency}'] if dependency else [])+[str(p)]
 return subprocess.check_output(args,text=True).strip().split(';')[0]
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='pilot':run(0,True)
 elif sys.argv[1]=='run':run(int(sys.argv[2]))
 elif sys.argv[1]=='submit-pilot':
  job=script('pilot',f'/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py pilot',node='qdd10nb24a01g1');save(C/'pilot-submission.json',dict(job=job,dependencies=[],cores=4,mem='16G',GPU_requested=False));print(job)
