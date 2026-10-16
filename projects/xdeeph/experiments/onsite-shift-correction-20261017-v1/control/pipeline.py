"""External post-inference scalar corrections; all numerical stages require CPU Slurm."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,zipfile,io,time,shutil,tomllib,tempfile,socket,threading,traceback,fcntl,csv
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path[:0]=[str(C/'deps'),str(C),str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import numpy as np
import h5py
from scipy import linalg
import storage_slim as slim
from evaluation import physical_consistency as pc
from pilot import graph_subset,rd,module
from learn import features,apply,fit
slim.BASE=E
exec((R/'experiments/cri3-exchange-j-20261016-v1/control/reservation.py').read_text())
class LocalTask(slim.Task):
 def __init__(self,task_id,destination,peak_bytes=12*2**30,**kwargs):
  self.reservation=Reservation(peak_bytes,Path(destination).parent)
  try:
   super().__init__(task_id,destination,peak_bytes=peak_bytes,**kwargs)
   self.reservation.start(self.scratch)
  except BaseException:
   self.reservation.close();raise
 def __exit__(self,typ,err,tb):
  import signal
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),source_hashes=self.hashes,node_local_scratch_preserved=str(self.scratch))
   save(self.dest/'receipt.json',self.receipt)
  self.reservation.close();return False
energy=module('energy2',R/'control/energy-validation-20261009-v1/analyze_energy.py')
step=module('old_cr_step',R/'experiments/cri3-j-error-decomposition-20261016-v1/control/step1.py')
NI=R/'experiments/ni3d-onsite-shift-20261012-v1';CJ=R/'experiments/cri3-exchange-j-20261016-v1'
GRAPHS={'NiBr2':R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz','CrI3':Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')}
VARIANTS=['full','without_magnetic','without_bond','without_onsite']
def load(p):return json.loads(Path(p).read_text())
def save(p,v):slim.save(p,v)
def models():return load(C/'models.json')
def dest(m):return E/'models'/m['id']
def split(m):return load(Path(m['split']))
def budget():
 size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())
 assert size<20*2**30,('20GiB shared budget exceeded; stop',size)
 return size
class Protection:
 def __init__(self,d):self.d=d;self.hashes={};self.d.mkdir(parents=True,exist_ok=True)
 def add(self,*paths):
  for path in paths:
   p=Path(path);h=slim.sha(p)
   if str(p) in self.hashes:assert self.hashes[str(p)]==h
   self.hashes[str(p)]=h
  save(self.d/'sha256-before.json',self.hashes)
 def finish(self):slim.verify(self.hashes);save(self.d/'sha256-after.json',dict(all_unchanged=True,files=self.hashes))
class Monitor:
 def __init__(self,p):
  self.p=p;self.rss=0;self.disk=0;self.stop=threading.Event();self.start=time.time();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def run(self):
  import psutil
  while not self.stop.wait(.5):
   rss=0
   for p in [psutil.Process()]+psutil.Process().children(recursive=True):
    try:rss+=p.memory_info().rss
    except psutil.Error:pass
   self.rss=max(self.rss,rss)
   try:self.disk=max(self.disk,sum(p.stat().st_size for p in self.p.rglob('*') if p.is_file()))
   except FileNotFoundError:pass
 def close(self,p,passed):
  self.stop.set();self.thread.join();save(p,dict(passed=passed,elapsed_seconds=time.time()-self.start,peak_RSS_bytes=self.rss,peak_scratch_bytes=self.disk,node=socket.gethostname(),job_id=os.environ['SLURM_JOB_ID'],share_bytes=budget()))
def record(z,i):return {n.split(':',1)[1][:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith(str(i)+':')}
def onsite(rec,sblocks):
 out=[]
 for edge,key in enumerate(rec['edge_key']):
  if np.all(key[:3]==0) and key[3]==key[4]:
   atom=int(key[3]);el=int(rec['x'][atom]);cats={28:[('Ni_d',range(9,14))],35:[('Br_p',range(3,9))],24:[('Cr_d',range(9,14))],53:[('I_s',range(3)),('I_p',range(3,9))]}[el]
   for category,ix in cats:
    ix=np.array(list(ix));out.append(dict(atom=atom,edge=edge,ix=ix,S=sblocks[edge][np.ix_(ix,ix)],category=category))
 return out
def labels(pred,dft,sites):
 y=[]
 for s in sites:
  b=dft[s['edge']]-pred[s['edge']];n=len(b)//2;h0=(b[:n,:n]+b[n:,n:])/2;h0=h0[np.ix_(s['ix'],s['ix'])];ov=s['S'];y.append(float(np.vdot(ov,h0).real/np.vdot(ov,ov).real))
 return np.array(y)
def write_train(p,rec,pred,dft,sites,sid):
 X,fg=features(rec,pred,sites);p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,X=X,y=labels(pred,dft,sites),categories=np.array([s['category'] for s in sites]),groups=np.array([sid]*len(sites)),feature_groups_json=np.array(json.dumps(fg)))
def ni_cached_train(m,limit=None):
 d=dest(m)/('train-pilot' if limit else 'train');d.mkdir(parents=True,exist_ok=True);protect=Protection(d/'protection');source=GRAPHS['NiBr2'];protect.add(source,m['split']);ids=split(m)['train'];ids=ids[:limit] if limit else ids
 old=NI/'retry2/models'/m['id']/'onsite'
 with zipfile.ZipFile(source) as z:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))}
  for sid in ids:
   p=old/f'{sid}.npz';protect.add(p)
   with np.load(p) as a:
    pred=[];dft=[];sites=[]
    for el in ['Ni','Br']:
     key='Sdd' if el=='Ni' else 'Spp';cat='Ni_d' if el=='Ni' else 'Br_p'
     for atom,pb,db,ov in zip(a[el+'_atom'],a[el+'_model'],a[el+'_DFT'],a[el+'_'+key]):
      sites.append(dict(atom=int(atom),edge=len(pred),ix=np.arange(len(ov)),S=ov,category=cat));pred.append(pb);dft.append(db)
   rec={k:rd(z,f'{lookup[sid]}:{k}') for k in ['x','pos','lattice','magmom']};write_train(d/f'{sid}.npz',rec,pred,dft,sites,sid)
 protect.finish();save(d/'completion.json',dict(done=True,structures=len(ids),train_only=True,reused_old_onsite=True))
def sb_for(rec,material,p):
 keys=rec['edge_key'];counts=np.where(rec['x']==28,14,19) if material=='NiBr2' else np.where(rec['x']==24,14,19)
 if material=='NiBr2':
  return counts,pc.decode_spatial_overlap(rec['overlap'],keys,counts,19)
 op=CJ/'overlap'/f'{str(rec["structure_id"]).split("_")[0]}.npz';p.add(op)
 with np.load(op) as a:
  bs=[a['entries'][lo:hi].reshape(a['counts'][k[3]],a['counts'][k[4]]) for k,lo,hi in zip(a['keys'],a['bounds'][:-1],a['bounds'][1:])];lk={tuple(k):b for k,b in zip(a['keys'],bs)}
 return counts,[lk[tuple(k)] for k in keys]
def scalar_add(pred,sites,deltas):
 out=[b.copy() for b in pred]
 for s,delta in zip(sites,deltas):
  n=len(out[s['edge']])//2;ix=np.r_[s['ix'],s['ix']+n];ii=np.ix_(ix,ix);change=float(delta)*linalg.block_diag(s['S'],s['S']);assert abs(change-change.conj().T).max()<1e-10;out[s['edge']][ii]+=change
 return out
def metrics(blocks,dft,sites):
 values=np.concatenate([(p-d).ravel() for p,d in zip(blocks,dft)])
 sub=[]
 for s in sites:
  b=blocks[s['edge']]-dft[s['edge']];n=len(b)//2;ix=np.r_[s['ix'],s['ix']+n];sub.extend(b[np.ix_(ix,ix)].ravel())
 return float(abs(values).mean()),float(np.sqrt(np.mean(abs(np.array(sub))**2)))
def evaluate(rec,pred,sites,S,material,graph,index,p):
 keys=rec['edge_key'];counts=np.where(rec['x']==28,14,19) if material=='NiBr2' else np.where(rec['x']==24,14,19);dft=pc.decode_graph_labels(rec['label'],rec['shape_mask'],keys,counts,19);X,_=features(rec,pred,sites);cats=np.array([s['category'] for s in sites]);modeldir=p/'learning';blocks=[dft,pred]+[scalar_add(pred,sites,apply(modeldir/'models.joblib',X,cats,v)) for v in VARIANTS]+[scalar_add(pred,sites,labels(pred,dft,sites))]
 energies=[];valence=[];mae=[];gaps=[]
 if material=='NiBr2':
  g=energy.geometry(graph,index)
  for h in blocks:
   ev,_=energy.eigens(h,g);energies.append(float(ev[:,108:288].sum(1).mean()));valence.append(energies[-1])
 else:
  grids=[(i/6,j/6,0) for i in range(6) for j in range(6)];sk=[step.assemble(keys,counts,[linalg.block_diag(s,s) for s in S],np.array(k),True)[0] for k in grids]
  for h in blocks:
   ee=[];vv=[]
   for k,s in zip(grids,sk):
    hk,_=step.assemble(keys,counts,h,np.array(k),True);ev=linalg.eigvalsh(hk,s,subset_by_index=[0,280],driver='gvx',check_finite=False);ee.append(ev[:280].sum());vv.append(ev[112:280].sum())
   energies.append(float(np.mean(ee)));valence.append(float(np.mean(vv)))
 for h in blocks:
  a,b=metrics(h,dft,sites);mae.append(a);gaps.append(b)
 return np.array(energies),np.array(mae),np.array(gaps),np.array(valence)
def x_for(rec,material,p):
 sid=str(rec['structure_id'])
 if material=='CrI3':
  f=CJ/'control/features.npz';p.add(f)
  with np.load(f) as a:return a['X'][list(map(str,a['ids'])).index(sid)]
 # Same direction-only J13 design as original regression: pair shell dot average.
 # Reuse exact retained features rather than reconstructing neighbor normalization.
 f=R/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz';p.add(f)
 with np.load(f) as a:return a['X'][list(map(str,a['structures'])).index(sid)]
def infer_chunk(m,kind,chunk,chunk_size=20):
 material=m['material'];ids=split(m)['train' if kind=='train' else 'validate'];ids=ids[chunk*chunk_size:(chunk+1)*chunk_size];assert ids
 taskdir=dest(m)/f'{kind}-tasks'/f'{chunk:03d}';p=Protection(taskdir/'protection');p.add(GRAPHS[material],m['split']);p.add(*[q for q in Path(m['source_model']).rglob('*') if q.is_file()]);auditid=split(m)['validate'][0] if kind=='validation' else split(m)['train'][0]
 if chunk==0 and kind=='validation' and m['id']!='NiBr2-G96-long':slim.POLICY.update(mode='audit',models=[m['id']],structures=[auditid])
 else:slim.POLICY.update(mode='stats-only',models=[],structures=[])
 peak_reserve=load(C/'full-resources.json')['scratch_reserve_bytes'];
 with LocalTask(m['id']+'-'+kind+str(chunk),taskdir/'run',peak_bytes=peak_reserve,model_id=m['id']) as t:
  mon=Monitor(t.scratch);passed=False
  try:
   graph=t.scratch/'graphs'/('onsite.infer-'+('HSwithM' if material=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();graph_subset(GRAPHS[material],ids,graph)
   runtime=t.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if material=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');p.add(base)
   cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(runtime),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   predictions=t.infer(cfg,graph);assert set(predictions)==set(ids)
   if kind=='validation':p.add(dest(m)/'learning/models.joblib')
   old_cr={}
   if kind=='validation' and material=='CrI3':
    oldfile=CJ/'band-energies.csv';p.add(oldfile)
    with oldfile.open() as f:old_cr={(r['structure_id'],r['source']):float(r['energy_eV']) for r in csv.DictReader(f) if r['band_range']=='all_occupied' and r['k_grid']=='6x6x1'}
   with zipfile.ZipFile(graph) as z:
    for i,sid in enumerate(ids):
     rec=record(z,i);assert rec['magmom'].dtype==np.float64
     with h5py.File(predictions[sid]) as h:assert h['entries'].dtype==np.complex128,('prediction precision',sid,h['entries'].dtype)
     counts,S=sb_for(rec,material,p);sites=onsite(rec,S);pred=pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);dft=pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
     output=dest(m)/kind/f'{sid}.npz';output.parent.mkdir(parents=True,exist_ok=True)
     if kind=='train':write_train(output,rec,pred,dft,sites,sid)
     else:
      ener,mae,gap,valence=evaluate(rec,pred,sites,S,material,graph,i,p=dest(m))
      if material=='CrI3':
       for col,source in [(0,'DFT'),(1,m['id'])]:assert abs(ener[col]-old_cr[(sid,source)])<=1e-8,('Cr baseline energy mismatch',sid,source,ener[col]-old_cr[(sid,source)])
      np.savez_compressed(output,structure=np.array(sid),material=np.array(material),energies=ener,energies_valence=valence,mae=mae,onsite_gap=gap,x=x_for(rec,material,p),geometry=np.array(sid.split('_')[0] if material=='CrI3' else 'all'))
     print('DONE',m['id'],kind,sid,flush=True);budget()
   # Task writes nonempty compact statistics before any owned raw cleanup.
   compact=[]
   for sid in ids:
    output=dest(m)/kind/f'{sid}.npz';slim.validate_statistics(output)
    compact.append(dict(path=str(output),bytes=output.stat().st_size,sha256=slim.sha(output)))
   save(t.dest/'completion.json',dict(done=True,structures=ids,kind=kind,raw_statistics_paths=[str(dest(m)/kind/f'{s}.npz') for s in ids],verified_statistics=compact));t.hashes.update(p.hashes)
   if chunk==0 and kind=='validation' and m['id']!='NiBr2-G96-long':t.audit(auditid)
   t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind=kind) for s in ids]);t.finish();p.finish();passed=True
  finally:mon.close(taskdir/'resources.json',passed)
def assemble_train(m,limit=None):
 directory=dest(m)/('train-pilot' if limit else 'train');ids=split(m)['train'];ids=ids[:limit] if limit else ids;values=[]
 for sid in ids:
  with np.load(directory/f'{sid}.npz') as a:values.append({k:a[k] for k in ['X','y','categories','groups']})
 path=dest(m)/('train-pilot.npz' if limit else 'train.npz');np.savez_compressed(path,**{k:np.concatenate([v[k] for v in values]) for k in values[0]});return path
def learning(m,pilot=False):
 if pilot:ni_cached_train(m,20)
 elif m['material']=='NiBr2':ni_cached_train(m)
 path=assemble_train(m,20 if pilot else None);d=dest(m)/('learning-pilot' if pilot else 'learning');d.mkdir(parents=True,exist_ok=True);scratch=Path(tempfile.mkdtemp(prefix='onsite-learning-',dir='/tmp'));mon=Monitor(scratch);passed=False
 try:
  os.environ['JOBLIB_TEMP_FOLDER']=str(scratch);fit(path,d);passed=True
 finally:mon.close(d/'resources.json',passed)
 if not pilot:save(d/'completion.json',dict(done=True,strict_train_only=True,models=m['id']))
def prepare():
 ni=[m for m in load(NI/'models.json') if m['stage']=='long'];cr=load(CJ/'control/models.json');ms=[]
 for m in ni+cr:
  m=dict(m);m['source_model']=m.get('source_model',m.get('source'));material=m['material'];base=R/'checkpoints'/material/('capacity-scan-gaussian-n96' if material=='NiBr2' else 'capacity-scan-gaussian-n160')/'dataset_split.json';actual=Path(m['source_model']).parent/'dataset_split.json';m['split']=str(actual if actual.exists() else base);assert load(m['split'])==load(base),('model split differs',m['id']);ms.append(m)
 save(C/'models.json',ms);save(E/'completion.json',dict(done=False,status='pilot_running',pilot_job='24906',predeclared=str(C/'predeclared.md')))
 (E/'report.md').write_text('尚未完成验证，不能判定 onsite 平移校正是否达到预设标准。\n\n预注册：control/predeclared.md。CPU pilot 作业24906先复现20个训练结构的旧能量与同子集J；正式结论只使用原validate，NiBr2 100结构、CrI3 196结构，test不参与选择或评价。\n')
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='prepare':prepare()
 else:
  assert os.environ.get('SLURM_JOB_ID'),'numerics only on CPU Slurm';m=models()[int(sys.argv[2])]
  if cmd=='learning':learning(m)
  elif cmd=='learning-pilot':learning(m,True)
  else:infer_chunk(m,cmd,int(sys.argv[3]))
