"""Read-only source helpers, explicit clipping, Pauli projections; CPU Slurm only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,zipfile,io,copy,tomllib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); V=R/'experiments/onsite-shift-correction-20261017-v1/control'
sys.path[:0]=[str(V),str(V/'deps'),str(R/'code')]
import pipeline as p
import numpy as np
from common.moment_clip import load_training_range,clip_magnetic_moments
from common import basis_semantics
load=p.load;save=p.save;rd=p.rd

def setup(E):
 p.E=E;p.C=E/'control';p.slim.BASE=E
 p.budget=lambda:sum(q.stat().st_size for q in E.rglob('*') if q.is_file())

def spinparts(H):
 n=H.shape[0]//2
 a=(H[:n,:n]+H[n:,n:])/2
 scalar=np.zeros_like(H);scalar[:n,:n]=a;scalar[n:,n:]=a
 return scalar,H-scalar

def transform(H,w):
 # Symmetric diagonal formula; use higher precision during encode when requested.
 s,v=spinparts(H)
 return s+w*v

def clipped_subset(m,ids,dest,records):
 """Source graph remains read-only; write fp64 inference inputs with clip receipts."""
 bounds=load_training_range(m['material'],m['split']);source=p.GRAPHS[m['material']]
 changes=[];nn=[];en=[]
 with zipfile.ZipFile(source) as z,zipfile.ZipFile(dest,'x') as out:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))}
  def put(k,v):
   b=io.BytesIO();np.save(b,v,allow_pickle=False);out.writestr(k+'.npy',b.getvalue())
  skip={'__num_graphs__','__info__:structure_num','__info__:all_structure_id','__info__:node_num_list','__info__:edge_num_list','__info__:dtype'}
  for n in z.namelist():
   if n.startswith('__') and n[:-4] not in skip:out.writestr(n,z.read(n))
  for i,sid in enumerate(ids):
   old=lookup[sid];atoms=rd(z,f'{old}:x')
   for n in z.namelist():
    if n.startswith(str(old)+':'):
     field=n.split(':',1)[1][:-4];v=rd(z,n[:-4])
     if field in ['pos','lattice','edge_attr','magmom']:v=v.astype(np.float64)
     if field=='magmom':
      v,rs=clip_magnetic_moments(v,atoms,m['material'],training_range=bounds)
      changes.extend([dict(structure=sid,**r) for r in rs])
     if field=='x':nn.append(len(v))
     if field=='edge_index':en.append(v.shape[1])
     put(f'{i}:{field}',v)
  for k,v in [('__num_graphs__',len(ids)),('__info__:structure_num',len(ids)),('__info__:all_structure_id',ids),('__info__:node_num_list',nn),('__info__:edge_num_list',en),('__info__:dtype','float64')]:put(k,np.asarray(v))
 save(records/'clipped-moments.json',changes)
 save(records/'moment-clip-provenance.json',dict(model=m['id'],material=m['material'],lower=bounds.lower,upper=bounds.upper,provenance=bounds.provenance,source=str(source),structures=ids))

def cfg(m,model):
 base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if m['material']=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml')
 c=tomllib.loads(base.read_text());c['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);c['data']['dataloader']['batch_size']=1
 return c

class KeepTask(p.LocalTask):
 """Never delete generated checkpoint/config/log data; archive before owned raw cleanup."""
 def finish(self):
  import shutil
  for name in ['runtime-model','config.toml','inference.log','runtime.json']:
   src=self.scratch/name
   if src.exists():
    dst=self.dest/'runtime-record'/name;dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():shutil.copytree(src,dst)
    else:shutil.copy2(src,dst)
  super().finish()

def infer_task(E,m,ids,root,callback,audit=False):
 assert os.environ.get('SLURM_JOB_ID'),'Numerical work requires Slurm'
 setup(E)
 p.slim.POLICY.update(mode='audit' if audit else 'stats-only',models=[m['id']] if audit else [],structures=[ids[0]] if audit else [])
 root.mkdir(parents=True,exist_ok=True)
 # Ni 50-structure pilot measured 2,028,026,550 bytes; reserve >=1.5x.
 reserve=512*2**20 if len(ids)==1 else (4 if m['material']=='NiBr2' else 8)*2**30
 with KeepTask(m['id']+'-'+root.name,root/'run',peak_bytes=reserve,model_id=m['id']) as t:
  graph=t.scratch/'graphs'/('round1.infer-'+('HSwithM' if m['material']=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir()
  clipped_subset(m,ids,graph,root)
  runtime=t.model(m['source_model'],m['epoch'],m['kind']);pred=t.infer(cfg(m,runtime),graph)
  assert set(pred)==set(ids)
  with zipfile.ZipFile(graph) as z:
   for i,sid in enumerate(ids):
    rec=p.record(z,i);counts=np.where(np.isin(rec['x'],[24,28]),14,19)
    dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
    hs=p.pc.read_hdf5_blocks(pred[sid],rec['edge_key'],counts)
    callback(sid,rec,counts,hs,dft,t,graph,i)
  save(t.dest/'statistics.json',dict(done=True,structures=ids,root=str(root)))
  t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='round1') for s in ids])
  if audit:t.audit(ids[0])
  t.finish()

def bootstrap_mean(values,median=False):
 a=np.asarray(values);rng=np.random.default_rng(20261027);idx=rng.integers(0,len(a),(2000,len(a)));fn=np.median if median else np.mean
 return [float(fn(a)),*np.quantile(fn(a[idx],axis=1),[.025,.975]).tolist()]

# Historical import helpers prepend their own control dirs. Restore this task's
# namespace priority before consumers import worker/submit; never run old submitters.
sys.path.insert(0,str(Path(__file__).resolve().parent))
