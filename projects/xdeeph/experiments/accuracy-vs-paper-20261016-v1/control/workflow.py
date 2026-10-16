import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1')
import sys,json,csv,io,zipfile,tomllib,hashlib,shutil,time,fcntl,tempfile,threading,subprocess,socket,math,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np,psutil,tomli_w
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/accuracy-vs-paper-20261016-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
sys.path.insert(0,str(R/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
load=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.new');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def fs(p):return load_json_command(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE'])['filesystems'][0]
def load_json_command(a):return json.loads(subprocess.check_output(a,text=True))
slim=SimpleNamespace(fs=fs)
def npy(z,k):return np.load(io.BytesIO(z.read(k)),allow_pickle=True)
exec((C/'merge.py').read_text());exec((C/'reservation.py').read_text())
MODELS=load(C/'models.json')
assert load(C/'space-estimate.json')['share_upper_bytes']<=20*2**30 or '--confirm-over-20gib' in sys.argv, 'Use --confirm-over-20gib for a share estimate over 20 GiB'
def verify():
 before=load(C/'sha256-before.json');after={p:sha(p) for p in before};v=dict(passed=before==after,files=len(before),changed=[p for p in before if before[p]!=after[p]],after=after);return v
class Monitor:
 def __init__(self,p):self.p=p;self.peak_bytes=0;self.peak_rss=0;self.stop=threading.Event();self.t=threading.Thread(target=self.run,daemon=True);self.t.start()
 def sample(self):
  self.peak_bytes=max(self.peak_bytes,tree_bytes(self.p));rss=0
  for proc in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:rss+=proc.memory_info().rss
   except psutil.Error:pass
  self.peak_rss=max(self.peak_rss,rss)
 def run(self):
  while not self.stop.wait(.5):self.sample()
 def close(self):self.sample();self.stop.set();self.t.join()
def csvout(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(index,pilot=False):
 m=MODELS[index];dest=E/'tasks'/m['id'];dest.mkdir(parents=True,exist_ok=False);started=time.time();status='failed';err=None;scratch=None;mon=None;reg=None
 try:
  reserve=16*2**30 if pilot else load(C/'formal-resources.json')[m['id']]['scratch_reserve_bytes'];reg=Reservation(reserve,dest)
  scratch=Path(tempfile.mkdtemp(prefix='accuracy-paper-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));reg.start(scratch);mon=Monitor(scratch)
  runtime=scratch/'model';runtime.mkdir();mp=Path(m['source'])
  for name in ['train.toml','variables.json']:shutil.copy2(mp/name,runtime/name)
  for kind in ['params','states']:
   q=mp/kind/'best.pytree'/f"epoch_{m['epoch']}";shutil.copytree(q,runtime/kind/'best.pytree'/q.name)
  d=scratch/'infer';d.mkdir();ids=m['test_ids']
  with zipfile.ZipFile(m['graph']) as z:allids=list(map(str,npy(z,'__info__:all_structure_id.npy')))
  indices=[allids.index(x) for x in ids];records=[dict(state_id=s,source_id=s,source_index=i) for s,i in zip(ids,indices)]
  gt='HSwithM' if m['material']=='NiBr2' else 'HwithM';graph=d/'inputs/graph'/f'test.infer-{gt}.memory.npz';merge_graph(graph,[(Path(m['graph']),list(zip(indices,records)))])
  cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['system'].update(device='cpu',float_type='fp64',random_seed=42);cfg['model'].update(model_dir=str(runtime),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph'].update(graph_type=gt,dataset_name='test');loader=dict(m['train_config']['data']['dataloader']);loader.update(batch_size=1,async_loading=False,num_workers=0,buffer_size=0);cfg['data']['dataloader']=loader
  (d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(ids=ids));save(dest/'config.json',cfg)
  env={**os.environ,'TMPDIR':str(scratch),'XDG_CACHE_HOME':str(scratch/'cache'),'MPLCONFIGDIR':str(scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(2*2**30),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code'),'OMP_NUM_THREADS':os.environ['SLURM_CPUS_PER_TASK']}
  with (dest/'inference.log').open('w') as f:res=subprocess.run([PY,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT)
  mon.sample();assert res.returncode==0,('inference exit',res.returncode)
  r=load(d/'runtime.json');assert r['success'] and r['x64'] and all('cpu' in x.lower() for x in r['devices']);save(dest/'runtime.json',r);calls=load(d/'actual-batches.json');assert [x['structure_id'] for x in calls]==ids;save(dest/'actual-batches.json',calls)
  files={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(files)==set(ids)
  rows=[];raw=[]
  with zipfile.ZipFile(graph) as z:
   mapping=npy(z,'__info__:elements_orbital_map.npy').item();common=int(npy(z,'__info__:common_orbital_num.npy'))
   for i,sid in enumerate(ids):
    keys=npy(z,f'{i}:edge_key.npy');shape=npy(z,f'{i}:shape_mask.npy');mask=npy(z,f'{i}:mask.npy');label=npy(z,f'{i}:label.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in npy(z,f'{i}:x.npy')]);valid=[v.real.astype(bool) for v in decode_graph_labels((shape&mask).astype(complex),shape,keys,counts,common)];labels=decode_graph_labels(label,shape,keys,counts,common);pred=read_hdf5_blocks(files[sid],keys,counts)
    diffs=[p-l for p,l in zip(pred,labels)];v=np.concatenate([x[w] for x,w in zip(diffs,valid)]);physical=np.concatenate([x.ravel() for x in diffs]);assert np.isfinite(v).all() and v.dtype==np.complex128
    row=dict(material=m['material'],model=m['id'],structure_id=sid,valid_n=len(v),valid_abs_sum_eV=float(abs(v).sum()),valid_ri_sum_eV=float((abs(v.real)+abs(v.imag)).sum()),physical_n=len(physical),physical_abs_sum_eV=float(abs(physical).sum()),physical_ri_sum_eV=float((abs(physical.real)+abs(physical.imag)).sum()),padded_n=int(shape.size),padding_n=int((~shape).sum()),excluded_physical_n=int((shape&~mask).sum()),padded_label_nonzero=int(np.count_nonzero(label[~shape])))
    assert 0 < row['valid_n'] <= row['physical_n'] <= row['padded_n']
    assert row['physical_n']+row['padding_n']==row['padded_n']
    assert row['valid_n']+row['excluded_physical_n']==row['physical_n']
    assert row['padded_label_nonzero']==0;rows.append(row);p=files[sid];raw.append(dict(structure_id=sid,bytes=p.stat().st_size,sha256=sha(p)))
    if pilot and index==4 and i==0:
     audit=E/'audit'/sid;audit.mkdir(parents=True,exist_ok=False);shutil.copy2(p,audit/'hamiltonian_pred.h5');save(audit/'receipt.json',dict(model=m['id'],structure_id=sid,sha256=sha(p),job_id=os.environ['SLURM_JOB_ID']))
  csvout(dest/'per-structure.csv',rows);save(dest/'raw-receipts.json',raw);status='done'
 except BaseException as e:err=repr(e);traceback.print_exc()
 finally:
  if mon:mon.close()
  if reg:
   if mon:reg.peak=max(reg.peak,mon.peak_bytes)
   reg.close()
  receipt=dict(status=status,error=err,model=m['id'],pilot=pilot,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-started,peak_scratch_bytes=mon.peak_bytes if mon else None,peak_rss_bytes=mon.peak_rss if mon else None,scratch=str(scratch),raw_scratch_deleted=False)
  if scratch:
   assert scratch.parent==Path('/tmp') and scratch.name.startswith('accuracy-paper-');shutil.rmtree(scratch);receipt['raw_scratch_deleted']=True
  save(dest/'completion.json',receipt)
 if status!='done':raise RuntimeError(err)
 return receipt
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='pilot':
  rr=[run(4,True),run(0,True)];v=verify();save(C/'sha256-after-pilot.json',v);assert v['passed'];save(E/'pilot.json',dict(status='done',job_id=os.environ['SLURM_JOB_ID'],tasks=rr,sha256_passed=v['passed']))
 elif mode=='formal':run(int(sys.argv[2]))
 elif mode=='verify':save(C/'sha256-after.json',verify())
