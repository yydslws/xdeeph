from lib import *
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import tomllib,h5py,time,fcntl,socket,signal,threading,shutil,math
from concurrent.futures import ProcessPoolExecutor
import storage_slim as slim
from regression import regress
slim.BASE=E;slim.CACHE=E/'control/unused-cache';slim.POLICY.update(mode='stats-only',models=[],structures=[])
s=module('weighted_mechanism',R/'control/storage-slim-20261011/v2/mechanism-slim.py')
os.environ['MPLCONFIGDIR']=str(E/'control/mpl')
G=None;PRED=None;W=1;GEOM=None;IDS=None;INDEX=None
def tree_bytes(p):
 total=0
 for directory,ds,fs in os.walk(p,followlinks=False):
  for n in fs:
   q=Path(directory,n)
   try:
    if not q.is_symlink():total+=q.stat().st_size
   except FileNotFoundError:pass
 return total
class Reservation:
 def __init__(self,reserve,dest):
  self.reserve=int(reserve);self.dest=dest;self.scratch=None;self.peak=0;self.stop=threading.Event()
  root=Path('/tmp/onsite-weighted-20261013-space');root.mkdir(exist_ok=True);gate=root/'registration.lock';key=f'{os.environ.get("SLURM_JOB_ID","local")}-{os.environ.get("SLURM_ARRAY_TASK_ID","0")}-{os.getpid()}'
  events=[]
  while True:
   with gate.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);others=0
    for p in root.glob('*.json'):
     if p.name==key+'.json':continue
     with p.open() as f:
      try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError:
       try:
        v=json.load(f);used=tree_bytes(v['scratch']) if v.get('scratch') else 0;others+=max(0,v['reserve_bytes']-used)
       except (ValueError,FileNotFoundError):
        events.append(dict(time=time.time(),event='unreadable_locked_file',path=str(p),counted_bytes=0))
    fs=slim.fs('/tmp');share=slim.fs('/share');free=shutil.disk_usage('/tmp').free;ok=fs['source']!=share['source'] and fs['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and free-others>self.reserve+2*2**30
    events.append(dict(time=time.time(),free_bytes=free,outstanding_reserved_bytes=others,reserve_bytes=self.reserve,ready=ok));save(dest/'space-registration.json',dict(hostname=socket.gethostname(),events=events))
    if ok:
     self.f=(root/(key+'.json')).open('w+');fcntl.flock(self.f,fcntl.LOCK_EX)
     self.update();break
   print('waiting for node-local disk, seconds=90',flush=True);time.sleep(90)
 def update(self):
  self.f.seek(0);self.f.truncate();json.dump(dict(reserve_bytes=self.reserve,scratch=str(self.scratch) if self.scratch else None),self.f);self.f.flush()
 def monitor(self):
  while not self.stop.wait(5):
   if self.scratch:self.peak=max(self.peak,tree_bytes(self.scratch))
 def start(self,p):self.scratch=p;self.update();self.thread=threading.Thread(target=self.monitor,daemon=True);self.thread.start()
 def close(self):
  self.stop.set()
  if hasattr(self,'thread'):self.thread.join()
  save(self.dest/'scratch-peak.json',dict(measured_peak_bytes=self.peak,reserve_bytes=self.reserve,sample_interval_seconds=5,margin=1.5));self.f.close()
class LocalTask(slim.Task):
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),node_local_scratch_preserved=str(self.scratch));slim.save(self.dest/'receipt.json',self.receipt)
  return False
def init(graph,w):
 global G,W,GEOM,IDS,INDEX
 s.initialize();G=s.G;W=w;z=zipfile.ZipFile(graph);IDS=list(map(str,rd(z,'__info__:all_structure_id')));INDEX={sid:i for i,sid in enumerate(IDS)};G['inferz']=z
 GEOM=s.energy.geometry(G['inp']['source'],G['ix'][G['inp']['train'][0]])
 G['onsite']=[]
 for e,k in enumerate(G['keys']):
  if np.all(k[:3]==0) and k[3]==k[4]:
   el=G['atoms'][k[3]];ix=np.arange(9,14) if el==28 else np.arange(3,9);n=G['counts'][k[3]];G['onsite'].append((e,el,np.r_[ix,ix+n]))
def one(item):
 sid,path=item;g=G;i=INDEX[sid]
 with h5py.File(path) as f:
  assert f['entries'].dtype==np.complex128 and np.array_equal(f['atom_pairs'][:],g['keys']) and np.array_equal(f['chunk_boundaries'][:],g['boundaries']);v=f['entries'][:]
 label=rd(g['inferz'],f'{i}:label').ravel()[g['perm']].astype(np.complex128);mask=(rd(g['inferz'],f'{i}:mask')&rd(g['inferz'],f'{i}:shape_mask')).ravel()[g['perm']]
 ndiag=[];nerr=[];berr=[]
 for e,el,ix in g['onsite']:
  lo,hi=g['boundaries'][e:e+2];b=v[lo:hi].reshape(*g['shapes'][e]);b[np.ix_(ix,ix)]/=W;d=b[np.ix_(ix,ix)]-label[lo:hi].reshape(*g['shapes'][e])[np.ix_(ix,ix)]
  if el==28:ndiag.extend(abs(np.diag(d)));nerr.extend(abs(d).ravel())
  else:berr.extend(abs(d).ravel())
 delta=v-label;assert np.isfinite(v).all()
 row=dict(structure=sid,Ni_d_diag_MAE=float(np.mean(ndiag)),Ni_d_full_MAE=float(np.mean(nerr)),Br_p_MAE=float(np.mean(berr)),all_MAE=float(abs(delta).mean()),supervised_MAE=float(abs(delta[mask]).mean()),supervised_abs_error_sum=float(abs(delta[mask]).sum()),physical_abs_error_sum=float(abs(delta).sum()),Ni_d_abs_error_sum=float(np.sum(nerr)),Br_p_abs_error_sum=float(np.sum(berr)))
 if sid in g['inp']['train']:
  hb=[v[a:b].reshape(*shape) for a,b,shape in zip(g['boundaries'][:-1],g['boundaries'][1:],g['shapes'])];ev,q=s.energy.eigens(hb,GEOM,verify=sid==g['inp']['train'][0]);row['energy']=float(ev[:,108:288].sum(1).mean())
 return row
def worker_open(graph):
 # Forked ZIP readers must have independent file descriptions/seek offsets.
 G['inferz']=zipfile.ZipFile(graph)
def fit(rows,dest):
 ref=np.load(M/'reference.npz');ids=list(map(str,ref['structures']));lookup={r['structure']:r for r in rows};tr=[lookup[s] for s in ids];x=ref['X'];ev=np.load(M/'DFT-training-occupied-eigenvalues.npy',mmap_mode='r');dft=ev[:,:,108:288].sum(2).mean(1);yy=np.column_stack([dft,[r['energy'] for r in tr]])
 j=-regress(x,yy,huber=True)[0][0,0,:]/27;draws=np.load(V/'bootstrap-structure-indices.npy');boots=[]
 for start in range(0,len(draws),25):
  q=draws[start:start+25];bj=-regress(x[q],yy[q],huber=True)[0][:,0,:]/27;boots.extend(bj[:,1]/bj[:,0])
 lo,hi=np.quantile(boots,[.025,.975]);np.savez_compressed(dest/'bootstrap.npz',ratios=boots,structure_draws=draws)
 validation=[r for r in rows if r['structure'] not in ids]
 return dict(J_ratio=float(j[1]/j[0]),J_CI95_low=float(lo),J_CI95_high=float(hi),DFT_J13=float(j[0]),model_J13=float(j[1]),Ni_d_diag_MAE=float(np.mean([r['Ni_d_diag_MAE'] for r in tr])),Ni_d_full_MAE=float(np.mean([r['Ni_d_full_MAE'] for r in tr])),Br_p_MAE=float(np.mean([r['Br_p_MAE'] for r in tr])),all_MAE=float(np.mean([r['all_MAE'] for r in tr])),validation_unweighted_MAE=float(np.mean([r['supervised_MAE'] for r in validation])) if validation else None,validation_physical_MAE=float(np.mean([r['all_MAE'] for r in validation])) if validation else None,bootstrap_n=len(draws),train_structures=300,validation_structures=len(validation))
def run(mode,index=0):
 pilot=mode=='pilot'
 if pilot:m=dict(id='pilot-original-best',source_model=str(MODEL),epoch=661,kind='best');w=1;graph=Path(load(M/'first-order-inputs.json')['graph'])
 else:m=load(E/'control/baselines.json' if mode=='baseline' else E/'control/checkpoints.json')[index];w=m['w'];graph=Path('/share/lws/projects/xdeeph/results/NiBr2/robust-implied-exchange-20261010-v1/inputs/graph/NiBr2-seed-400-x64.infer-HSwithM.memory.npz')
 dest=E/('pilot' if pilot else 'metrics')/m['id'];regdest=E/'control/space'/m['id'];regdest.mkdir(parents=True,exist_ok=False)
 # Historical 300-structure raw measurement plus the full 8GiB cache cap and
 # model/config overhead; subsequent tasks use the newly measured pilot peak.
 historical_raw=6254449561;reserve=math.ceil((historical_raw*(1 if pilot else 4/3)+8*2**30+256*2**20)*1.5)
 if not pilot:
  peak=load(E/'control/space/pilot-original-best/scratch-peak.json')['measured_peak_bytes']*4/3
  # Scale the measured 300-structure peak to 400 structures (same model/JIT
  # shapes); later same-size measurements can raise this basis, never lower it.
  for p in (E/'control/space').glob('*/scratch-peak.json'):
   if p.parent.name!='pilot-original-best':peak=max(peak,load(p)['measured_peak_bytes'])
  reserve=math.ceil(peak*1.5)
 reservation=Reservation(reserve,regdest)
 try:
  with LocalTask(m['id'],dest,peak_bytes=reserve,model_id=m['id']) as t:
   reservation.start(t.scratch);model=t.model(m['source_model'],m['epoch'],m['kind'],target_mode='best',ensure_vr_focus=True);cfg=tomllib.loads((R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch']);cfg['data']['dataloader']['batch_size']=1
   assert cfg['model']['diffusion_iterations']==2
   with zipfile.ZipFile(graph) as z:assert rd(z,'0:magmom').dtype==np.float64
   pred=t.infer(cfg,graph);init(graph,w);assert set(pred)==set(IDS)
   with ProcessPoolExecutor(max_workers=int(os.environ.get('SLURM_CPUS_PER_TASK','8')),initializer=worker_open,initargs=(str(graph),)) as pool:rows=list(pool.map(one,[(sid,str(pred[sid])) for sid in IDS]))
   csvout(dest/'per-structure.csv',[dict(r,energy=r.get('energy','')) for r in rows]);result=fit(rows,dest);result.update(done=True,model=m['id'],epoch=m['epoch'],kind=m['kind'],w=w,precision='N3 fp64 bs1 float64 magmom complex128 diffusion_iterations2',valence=[109,288],k_points=16)
   if pilot:
    expected=.72411149;result.update(expected_J_ratio=expected,pilot_agrees=abs(result['J_ratio']-expected)<1e-7)
    sums={k:sum(r[k] for r in rows) for k in ['supervised_abs_error_sum','physical_abs_error_sum','Ni_d_abs_error_sum','Br_p_abs_error_sum']};fraction=(sums['Ni_d_abs_error_sum']+sums['Br_p_abs_error_sum'])/sums['supervised_abs_error_sum'];result.update(loss_mask_sums=sums,supervised_target_fraction=fraction,supervised_ideal_w=1/fraction-1,supervised_weighted_fraction16=16*fraction/(1-fraction+16*fraction));assert result['pilot_agrees'],result
    save(E/'control/pilot-comparison.json',result)
   save(dest/'completion.json',result);t.receipt['manifest']=dict(path=str(graph),sha256=sha(graph),records=[dict(state_id=sid,source_id=sid) for sid in IDS]);reservation.peak=max(reservation.peak,tree_bytes(t.scratch));t.finish()
 finally:reservation.close()
 print(json.dumps(result),flush=True)
def reduce_pilot():
 old=E/'pilot/pilot-original-best';receipt=load(old/'receipt.json');scratch=Path(receipt['scratch']);assert receipt['status']=='failed' and scratch.is_dir() and receipt['task_id']=='pilot-original-best'
 graph=Path(load(M/'first-order-inputs.json')['graph']);dest=E/'pilot/pilot-original-best-reduced';dest.mkdir(exist_ok=False)
 reserve=math.ceil(load(E/'control/space/pilot-original-best/scratch-peak.json')['measured_peak_bytes']*1.5);regdest=E/'control/space/pilot-reduction';regdest.mkdir(exist_ok=False);reservation=Reservation(reserve,regdest)
 # Recover only this experiment's verified successful inference. No old
 # experiment, failed foreign scratch or source checkpoint is cleaned.
 t=LocalTask.__new__(LocalTask);t.id='pilot-original-best';t.dest=dest;t.scratch=scratch;t.token=(scratch/'.owned-task').read_text();t.policy=slim.POLICY.copy();t.model_id=t.id;t.receipt=receipt;t.receipt.update(status='running',reduction_retry=True,reused_inference_job=20557)
 t.hashes={q:d['start_sha256'] for q,d in load(E/'preservation-check.json')['files'].items()};t.hashes.update(slim.protect([graph]))
 try:
  with t:
   reservation.start(scratch);pred={r['state_id']:r['path'] for r in receipt['raw'] if r['name']=='hamiltonian_pred.h5'};init(graph,1);assert set(pred)==set(IDS)
   for r in receipt['raw']:assert Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256']
   with ProcessPoolExecutor(max_workers=int(os.environ.get('SLURM_CPUS_PER_TASK','8')),initializer=worker_open,initargs=(str(graph),)) as pool:rows=list(pool.map(one,[(sid,pred[sid]) for sid in IDS]))
   csvout(dest/'per-structure.csv',rows);result=fit(rows,dest);expected=.72411149;result.update(done=True,model='pilot-original-best',epoch=661,kind='best',w=1,expected_J_ratio=expected,pilot_agrees=abs(result['J_ratio']-expected)<1e-7,reused_inference_job=20557,reduction_job=os.environ.get('SLURM_JOB_ID'));assert result['pilot_agrees'],result
   sums={k:sum(r[k] for r in rows) for k in ['supervised_abs_error_sum','physical_abs_error_sum','Ni_d_abs_error_sum','Br_p_abs_error_sum']};fraction=(sums['Ni_d_abs_error_sum']+sums['Br_p_abs_error_sum'])/sums['supervised_abs_error_sum'];result.update(loss_mask_sums=sums,supervised_target_fraction=fraction,supervised_ideal_w=1/fraction-1,supervised_weighted_fraction16=16*fraction/(1-fraction+16*fraction))
   save(E/'control/pilot-comparison.json',result);save(dest/'completion.json',result);t.receipt['manifest']=dict(path=str(graph),sha256=sha(graph),records=[dict(state_id=sid,source_id=sid) for sid in IDS]);reservation.peak=max(reservation.peak,tree_bytes(scratch));t.finish()
 finally:reservation.close()
 print(json.dumps(result),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='pilot-reduce':reduce_pilot()
 else:run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
