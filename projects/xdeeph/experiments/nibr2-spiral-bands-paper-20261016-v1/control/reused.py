class Monitor:
 def __init__(self,p):self.p=p;self.peak_bytes=0;self.peak_rss=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def sample(self):
  self.peak_bytes=max(self.peak_bytes,tree_bytes(self.p));rss=0
  for p in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:rss+=p.memory_info().rss
   except psutil.Error:pass
  self.peak_rss=max(self.peak_rss,rss)
 def run(self):
  while not self.stop.wait(.5):self.sample()
 def close(self):self.sample();self.stop.set();self.thread.join()

def model_copy(m):
 d=scratch/m['id'];d.mkdir()
 for n in ['train.toml','variables.json']:shutil.copy2(Path(m['source'])/n,d/n)
 for kind in ['params','states']:
  p=Path(m['source'])/kind/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"
  if p.exists():shutil.copytree(p,d/kind/f"{m['kind']}.pytree"/p.name)
 text=(d/'train.toml').read_text()
 if 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):(d/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
 return d

def infer(m,model,records,tag,reference=None,observe=True):
 d=scratch/tag;d.mkdir();graph=geo.write_graph(d/'inputs/graph'/f'{tag}.infer-HSwithM.memory.npz',meta,records)
 geo.MODEL=m;cfg=geo.config(model,1);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag;cfg['system']['note']='NiBr2 spiral energy CPU fp64 batch_size=1'
 (d/'inputs/.jax_jit_cache').symlink_to(scratch/'jax-cache',target_is_directory=True);(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(observe=observe,corrected=reference is not None,padding_reference=reference))
 env={**os.environ,'TMPDIR':str(scratch),'TMP':str(scratch),'TEMP':str(scratch),'XDG_CACHE_HOME':str(scratch/'cache'),'MPLCONFIGDIR':str(scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(8*2**30),'PYTHONPATH':str(R/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(R/'code')}
 print('INFER',tag,flush=True);save(C/('progress-'+tag+'.json'),dict(job_id=os.environ['SLURM_JOB_ID'],current=tag,elapsed_seconds=time.time()-started));t=time.time()
 with (C/(tag+'.log')).open('w') as f:subprocess.run([PY,'-B',str(C/'runner.py'),str(d/'config.toml'),str(d/'runtime.json'),str(d/'options.json')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
 runtime=load(d/'runtime.json');assert runtime['x64'] and all('cpu' in v.lower() for v in runtime['devices']);pred={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(pred)=={str(a['structure_id']) for a in records}
 receipt=dict(code_sha256={name:sha(C/name) for name in ['runner.py','workflow.py','geometry.py']},tag=tag,model=m['id'],job_id=os.environ['SLURM_JOB_ID'],seconds=time.time()-t,runtime=runtime,configuration=cfg,graph_sha256=sha(graph),raw=[dict(structure=sid,bytes=p.stat().st_size,sha256=sha(p)) for sid,p in pred.items()]);save(C/(tag+'-receipt.json'),receipt);timings.append(dict(tag=tag,seconds=receipt['seconds'],structures=len(records),max_atoms=max(len(a['x']) for a in records)));mon.sample()
 return d,graph,pred,runtime

def discard(d):
 assert d.parent==scratch and d.is_dir() and not d.is_symlink();mon.sample();shutil.rmtree(d)

def blocks(graph,p):
 with zipfile.ZipFile(graph) as z:
  keys=geo.rd(z,'0:edge_key');x=geo.rd(z,'0:x');mapping=geo.rd(z,'__info__:elements_orbital_map').item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in x]);common=int(geo.rd(z,'__info__:common_orbital_num'));sb=pc.decode_spatial_overlap(geo.rd(z,'0:overlap'),keys,counts,common);lat=geo.rd(z,'0:lattice')
 with h5py.File(p) as f:assert f['entries'].dtype==np.dtype('complex128')
 hb=pc.read_hdf5_blocks(p,keys,counts);return hb,keys,counts,lat,sb,int(np.sum(x==28))
