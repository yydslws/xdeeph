import os,sys,json,time,subprocess,tempfile,threading,shutil,fcntl,socket,math,traceback,tomllib,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np,h5py,psutil,tomli_w
import geometry as geom
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];PY='/share/lws/environments/deeph-xlafix/bin/python'
models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
def save(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def fs(p):return json.loads(subprocess.check_output(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
slim=SimpleNamespace(fs=fs);exec((C/'reservation.py').read_text())
class Monitor:
 def __init__(self,p):self.p=p;self.peak=0;self.rss=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def sample(self):
  self.peak=max(self.peak,tree_bytes(self.p));total=0
  for proc in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:total+=proc.memory_info().rss
   except psutil.Error:pass
  self.rss=max(self.rss,total)
 def run(self):
  while not self.stop.wait(.5):self.sample()
 def close(self):self.sample();self.stop.set();self.thread.join()
class Task:
 def __init__(self,index,destination=None,resources='gate-resources.json'):
  self.model=models[index];self.dest=Path(destination) if destination else E/'gates'/self.model['id'];self.dest.mkdir(parents=True,exist_ok=True);self.start=time.time();reserve=8*2**30
  if (C/resources).exists():reserve=json.loads((C/resources).read_text())['scratch_reserve_bytes']
  self.reservation=Reservation(reserve,self.dest);self.scratch=Path(tempfile.mkdtemp(prefix='cri3-nanotube-gate-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));self.reservation.start(self.scratch);self.monitor=Monitor(self.scratch)
  self.runtime=self.scratch/'model';self.runtime.mkdir();mp=Path(self.model['source'])
  for n in ['train.toml','variables.json']:shutil.copy2(mp/n,self.runtime/n)
  for kind in ['params','states']:
   p=mp/kind/'best.pytree'/f'epoch_{self.model["epoch"]}';shutil.copytree(p,self.runtime/kind/'best.pytree'/p.name)
  self.seq=0;self.results={};self.runs=[]
 def infer(self,tag,meta,records,ids,mode='normal',reference=None,refedges=None,audit=False):
  self.seq+=1;d=self.scratch/f'{self.seq:03}-{tag}';d.mkdir();graph=d/'inputs/graph'/f'{tag}.infer-HwithM.memory.npz';geom.write_graph(graph,meta,records,ids)
  cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['system'].update(device='cpu',float_type='fp64');cfg['model'].update(model_dir=str(self.runtime),load_model_epoch=self.model['epoch'],diffusion_iterations=self.model['diffusion_iterations']);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag;cfg['data']['dataloader']['batch_size']=1;cfg['data']['dataloader']['edge_budget']=max(8192,2*max(len(r['edge_key']) for r in records));(d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(mode=mode,ids=ids,batches=[[i] for i in range(len(ids))],reference=reference or {},reference_nononsite_edges=refedges))
  env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':os.environ['SLURM_CPUS_PER_TASK'],'TMPDIR':str(self.scratch),'XDG_CACHE_HOME':str(self.scratch/'cache'),'MPLCONFIGDIR':str(self.scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(self.scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(2*2**30),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code')};start=time.time()
  log=self.dest/(tag+'.log')
  with log.open('w') as f:p=subprocess.run([PY,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT)
  assert p.returncode==0,f'inference failed {tag}, see {log}'
  calls=json.loads((d/'actual-batches.json').read_text());runtime=json.loads((d/'runtime.json').read_text());assert runtime['success'] and runtime['x64'] and all('cpu' in x.lower() for x in runtime['devices'])
  files={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(files)==set(ids),(list(files),ids)
  out={}
  for sid,p in files.items():
   if audit:
    dest=E/'audit';dest.mkdir(exist_ok=True);shutil.copy2(p,dest/'hamiltonian_pred.h5')
   with h5py.File(p) as h:
    pairs=h['atom_pairs'][()];entries=h['entries'][()];bound=h['chunk_boundaries'][()];shapes=h['chunk_shapes'][()];out[sid]={tuple(map(int,k)):entries[bound[e]:bound[e+1]].reshape(tuple(shapes[e])).astype(np.complex128) for e,k in enumerate(pairs)}
  receipt=dict(tag=tag,seconds=time.time()-start,calls=calls,runtime=runtime);save(self.dest/(tag+'-receipt.json'),receipt);self.runs.append(receipt);self.monitor.sample();shutil.rmtree(d);print('DONE',self.model['id'],tag,receipt['seconds'],flush=True);return out,calls
 def close(self,success,error=None):
  self.monitor.close();self.reservation.peak=max(self.reservation.peak,self.monitor.peak);self.reservation.close();save(self.dest/'checks.json',dict(self.results,passed=success,error=error));save(self.dest/'receipt.json',dict(job_id=os.environ['SLURM_JOB_ID'],model=self.model['id'],passed=success,error=error,elapsed_seconds=time.time()-self.start,peak_RSS_bytes=self.monitor.rss,peak_scratch_bytes=self.monitor.peak,node=socket.gethostname(),scratch_removed=True));shutil.rmtree(self.scratch)

def run(index):
 t=Task(index)
 try:
  assert json.loads((E/'validation/checks.json').read_text())['passed']
  if (E/'structure.json').exists():g=json.loads((E/'structure.json').read_text());ids,meta,base=geom.source()
  else:g,meta,base=geom.mean_geometry();ids,_,_=geom.source()
  m=t.model;split=json.loads((Path(m['source']).parent/'dataset_split.json').read_text());selected=sorted(split['validate'])[:16];assert len(selected)==16
  with zipfile.ZipFile(geom.GRAPH) as z:records=[geom.payload(z,ids.index(s)) for s in selected]
  # One real validation geometry, original I moments versus zero I moments.
  orig=records[0];zero=dict(orig,magmom=orig['magmom'].copy());zero['magmom'][orig['x']==53,1:]=0
  pred,_=t.infer('iodine-moment',meta,[orig,zero],['I-original','I-zero']);a=pred['I-original'];b=pred['I-zero'];delta=max(float(abs(a[k]-b[k]).max()) for k in a);t.results['iodine_moment_max_H_difference_eV']=delta;save(t.dest/'checks.json',t.results);assert delta<=1e-12,f'I moment gate max H diff {delta}'
  del pred,a,b
  # Calibration uses sixteen validation structures, each batch_size=1.
  pred,calls=t.infer('calibration',meta,records,selected,'observe');del pred
  reference={}
  for layer in calls[0]['layers']:
   path=layer['path'];reference[path]={}
   for sec in 'EO':
    values=[next(l for l in c['layers'] if l['path']==path)['sectors'][sec]['Qpad'] for c in calls];reference[path][sec]={'Qpad_ref':float(np.mean(values)),'Qpad_values':values}
  counts=[int(np.sum(~((r['edge_key'][:,3]==r['edge_key'][:,4])&np.all(r['edge_key'][:,:3]==0,axis=1)))) for r in records];refedges=float(np.mean(counts));save(t.dest/'calibration.json',dict(reference=reference,reference_nononsite_edges=refedges,validation_ids=selected,nononsite_edges_per_structure=counts,batch_size=1))
  planes=[]
  for size in [2,4]:
   x,pos,lat=geom.plane(g,(size,size));keys,blocks=geom.overlap(x,pos,lat,t.scratch/f'overlap-{size}');planes.append(geom.record(base,x,pos,lat,keys,g['Cr_median_train_moment_uB']));del blocks
  p32,_=t.infer('plane32',meta,[planes[0]],['plane32'],'supercell',reference,refedges);p128,_=t.infer('plane128',meta,[planes[1]],['plane128'],'supercell',reference,refedges)
  def geomkey(k,dims):
   rx,ry,rz,i,j=k;cell=lambda a:np.array([a//8//dims,a//8%dims,0]);shift=cell(j)-cell(i)+np.array([rx,ry,rz])*[dims,dims,1];return (i%8,j%8,*map(int,shift))
  table={}
  for k,b in p32['plane32'].items():table.setdefault(geomkey(k,2),b)
  num=den=0.;maxabs=0
  for k,b in p128['plane128'].items():
   ref=table[geomkey(k,4)];num+=float(np.sum(abs(b-ref)**2));den+=float(np.sum(abs(ref)**2));maxabs=max(maxabs,float(abs(b-ref).max()))
  rel=float(np.sqrt(num/den));t.results.update(supercell_relative_H_difference=rel,supercell_max_abs_H_difference_eV=maxabs,reference_nononsite_edges=refedges,calibration_structures=16,plane32_edges=len(planes[0]['edge_key']),plane128_edges=len(planes[1]['edge_key']));save(t.dest/'checks.json',t.results);assert rel<=1e-10,f'Supercell gate failed: relative difference {rel}'
  t.close(True)
 except Exception as ex:traceback.print_exc();t.close(False,repr(ex));raise
import zipfile
if __name__=='__main__':run(int(sys.argv[1]))
