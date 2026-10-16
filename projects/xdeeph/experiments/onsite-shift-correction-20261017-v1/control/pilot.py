import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,time,zipfile,io,tomllib,shutil,importlib.util
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parents[1]; C=E/'control'
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2'),str(R/'control/robust-implied-exchange-20261010-v1'),str(R/'experiments/ni3d-onsite-shift-20261012-v1/control')]
import storage_slim as slim
from onsite_lib import module
from regression import regress
energy=module('energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')
from evaluation import physical_consistency as pc
import psutil,threading,socket
slim.BASE=E;slim.POLICY.update(mode='audit',models=['NiBr2-G96-long'],structures=[])
def load(p):return json.loads(Path(p).read_text())
def save(p,v):slim.save(p,v)
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
def graph_subset(source,ids,dest):
 with zipfile.ZipFile(source) as z,zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED) as out:
  allids=list(map(str,rd(z,'__info__:all_structure_id')));lookup={sid:i for i,sid in enumerate(allids)};nn=[];en=[]
  def put(name,v):
   b=io.BytesIO();np.save(b,v,allow_pickle=True);out.writestr(name+'.npy',b.getvalue())
  skip={'__num_graphs__','__info__:structure_num','__info__:all_structure_id','__info__:node_num_list','__info__:edge_num_list','__info__:dtype'}
  for n in z.namelist():
   if n.startswith('__') and n[:-4] not in skip:out.writestr(n,z.read(n))
  for i,sid in enumerate(ids):
   prefix=str(lookup[sid])+':'
   for n in z.namelist():
    if n.startswith(prefix):
     field=n.split(':',1)[1][:-4];v=rd(z,n[:-4]);v=v.astype(np.float64) if field in ['magmom','pos','lattice','edge_attr'] else v
     put(f'{i}:{field}',v)
     if field=='x':nn.append(len(v))
     if field=='edge_index':en.append(v.shape[1])
  for k,v in [('__num_graphs__',len(ids)),('__info__:structure_num',len(ids)),('__info__:all_structure_id',np.array(ids)),('__info__:node_num_list',nn),('__info__:edge_num_list',en),('__info__:dtype','float64')]:put(k,np.asarray(v))
def main():
 start=time.time();m=next(m for m in load(R/'experiments/ni3d-onsite-shift-20261012-v1/models.json') if m['id']=='NiBr2-G96-long');old=R/'experiments/ni3d-onsite-shift-20261012-v1/retry2/models'/m['id'];inp=load(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/first-order-inputs.json');source=Path(inp['source']);ids=inp['train'][:20];slim.POLICY['structures']=[ids[0]]
 sourcepaths=[source,old/'statistics.npz',old/'global-gauge.json',R/'experiments/ni3d-onsite-shift-20261012-v1/models.json',R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml']
 sourcepaths += [p for p in Path(m['source_model']).rglob('*') if p.is_file()]
 sourcepaths += list((Path(m['source_model']).parent).glob('dataset_split.json'))
 before=slim.protect(sourcepaths);save(C/'pilot-sha256-before.json',before)
 with slim.Task('onsite-correction-pilot',E/'pilot',peak_bytes=8*2**30,model_id=m['id']) as t:
  t.hashes.update(before);scratch=t.scratch;graph=scratch/'graphs/pilot.infer-HSwithM.memory.npz';graph.parent.mkdir();graph_subset(source,ids,graph)
  runtime=t.model(m['source_model'],m['epoch'],m['kind']);cfg=tomllib.loads((R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml').read_text());cfg['model'].update(model_dir=str(runtime),load_model_epoch=m['epoch']);cfg['data']['dataloader']['batch_size']=1
  peak=[0,0];done=threading.Event()
  def monitor():
   while not done.wait(.5):
    procs=[psutil.Process()]+psutil.Process().children(recursive=True);rss=0
    for proc in procs:
     try:rss+=proc.memory_info().rss
     except psutil.Error:pass
    peak[0]=max(peak[0],rss);peak[1]=max(peak[1],sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file()))
  thread=threading.Thread(target=monitor,daemon=True);thread.start()
  try:
   pred=t.infer(cfg,graph);assert set(pred)==set(ids)
   with np.load(old/'statistics.npz') as a:oldids=list(map(str,a['structures']));olde=a['energies'][:,0].copy()
   c=load(old/'global-gauge.json')['c'];rows=[];xx=[]
   # Old energies have one model-wide global gauge removed: +180*c restores raw valence energy.
   for i,sid in enumerate(ids):
    g=energy.geometry(graph,i);hb=pc.read_hdf5_blocks(pred[sid],g[0],g[1]);ev,q=energy.eigens(hb,g,verify=i==0);e=float(ev[:,108:288].sum(1).mean());ref=float(olde[oldids.index(sid)]+180*c);rows.append(dict(structure_id=sid,energy=e,reference=ref,difference=e-ref));print('PILOT',sid,e-ref,flush=True)
   mech=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/reference.npz'
   # Protect before reading and compare the identical 20-structure Huber fit, never the 300-structure point estimate.
   t.hashes.update(slim.protect([mech]))
   with np.load(mech) as a:idx=[list(map(str,a['structures'])).index(s) for s in ids];x=a['X'][idx]
   newj=float((-regress(x,np.array([r['energy'] for r in rows])[:,None],huber=True)[0]/27)[0,0,0]);oldj=float((-regress(x,np.array([r['reference'] for r in rows])[:,None],huber=True)[0]/27)[0,0,0]);passed=max(abs(r['difference']) for r in rows)<=1e-8 and abs(newj-oldj)<=1e-8
   save(E/'pilot/comparison.json',dict(passed=bool(passed),rows=rows,new_J13=newj,old_same_subset_J13=oldj,J_absolute_difference=abs(newj-oldj),full_old_sample_is_train=True,gate_tolerance=1e-8))
   assert passed,'Pilot baseline mismatch: do not submit full'
   t.audit(ids[0]);t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='pilot-training') for s in ids]);t.finish()
  finally:
   done.set();thread.join();save(C/'pilot-resources.json',dict(elapsed_seconds=time.time()-start,peak_RSS_bytes=peak[0],peak_scratch_bytes=peak[1],node=socket.gethostname(),job_id=os.environ['SLURM_JOB_ID']))
 slim.verify(before);save(C/'pilot-sha256-after.json',dict(all_unchanged=True,files=before));print('PILOT PASSED',flush=True)
if __name__=='__main__':main()
