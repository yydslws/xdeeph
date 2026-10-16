import os,sys,json,time,math,subprocess,tempfile,shutil,socket,traceback,tomllib,threading,fcntl,itertools,csv,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,h5py,tomli_w
from scipy import linalg
from step1 import R,E,C,OLD,sha,save,rd,record,Monitor,tree,assemble,decode_graph_labels,geom
PYTHON='/share/lws/environments/deeph-xlafix/bin/python'
def fs(p):return json.loads(subprocess.check_output(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE']))['filesystems'][0]
slim=SimpleNamespace(fs=fs)
exec((C/'reservation.py').read_text())
def protect(paths):
 p=C/'sha256-before.json';v=json.loads(p.read_text())
 for path in paths:
  path=Path(path)
  if str(path) in v:assert sha(path)==v[str(path)],('protected source changed',str(path))
  else:v[str(path)]=sha(path)
 save(p,v)
def initialize():
 groups=json.loads((C/'groups.json').read_text());receipts=[json.loads((E/'tasks'/('overlap-'+g)/'receipt.json').read_text()) for g in groups];assert all(r['passed'] for r in receipts)
 save(E/'overlap-checks.json',dict(passed=True,geometries=len(receipts),structures=sum(len(r['structures']) for r in receipts),S_min_eigenvalue=min(r['S_min_eigenvalue'] for r in receipts),minimum_gap_eV=min(r['minimum_gap_eV'] for r in receipts),S_total_bytes=sum(r['S_file_bytes'] for r in receipts),kpoints=receipts[0]['kpoints']))
 protect([R/'experiments/bs4-model-fix-check-20261016-v1/control/reservation.py',OLD/'control/infer_runner.py',R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'])
 with zipfile.ZipFile(geom.GRAPH) as z:
  meta={n[:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith('__')};np.savez(C/'graph-meta.npz',**meta)
  mean=np.mean([rd(z,f'{items[0]["index"]}:pos') for items in groups.values()],axis=0)
  r=record(z,0);cr=np.where(r['x']==24)[0];lat=r['lattice'].reshape(3,3);normal=np.cross(lat[0],lat[1]);normal/=np.linalg.norm(normal)
  matrices=np.zeros((3,8,8));distances=[[],[],[]]
  for ai,i in enumerate(cr):
   for aj,j in enumerate(cr):
    for shift in itertools.product(range(-2,3),range(-2,3),[0]):
     d=float(np.linalg.norm(mean[j]+np.array(shift)@lat-mean[i]));s=0 if 3<d<5.5 else 1 if 5.5<d<7.55 else 2 if 7.55<d<9 else -1
     if s>=0:matrices[s,ai,aj]+=.5;distances[s].append(d)
  assert np.allclose(matrices.sum(axis=(1,2)),[12,24,12]),matrices.sum(axis=(1,2))
  classes=[]
  for s in range(3):
   found=next((t for t in classes if np.array_equal(matrices[s],matrices[t[0]])),None)
   if found is None:classes.append([s])
   else:found.append(s)
  names=['J'+''.join(str(s+1) for s in t) for t in classes]+['K'];X=[];ids=[];geometry=[]
  for g,items in groups.items():
   for item in items:
    mag=rd(z,f'{item["index"]}:magmom')[cr];theta,phi=np.deg2rad(mag[:,2]),np.deg2rad(mag[:,3]);directions=np.c_[np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)];dot=directions@directions.T
    X.append([-float(np.sum(matrices[t[0]]*dot)) for t in classes]+[-float(np.sum((directions@normal)**2))]);ids.append(item['id']);geometry.append(g)
  X=np.array(X);ids=np.array(ids);geometry=np.array(geometry)
  for g in groups:
   a=geometry==g
   # Per-geometry demeaning eliminates exactly one E0 per geometry.
  Xc=X.copy()
  for g in groups:Xc[geometry==g]-=Xc[geometry==g].mean(axis=0)
  assert np.linalg.matrix_rank(Xc)==len(names),('features rank deficient',np.linalg.svd(Xc)[1])
  np.savez(C/'features.npz',X=X,ids=ids,geometry=geometry,names=np.array(names));save(C/'shells.json',dict(coefficients=names,merged_shells=[[s+1 for s in t] for t in classes],pair_multiplicities=matrices.tolist(),pairs_per_shell=matrices.sum(axis=(1,2)).tolist(),distance_ranges_A=[[min(ds),max(ds)] for ds in distances],feature_rank=int(np.linalg.matrix_rank(Xc)),feature_singular_values=np.linalg.svd(Xc,compute_uv=False).tolist(),normal=normal.tolist(),geometry_position_source='mean of 100 geometries; shell distance intervals (3,5.5),(5.5,7.55),(7.55,9) Angstrom'))
 save(C/'stage2-ready.json',dict(passed=True))
def overlap(g):
 with np.load(E/'overlap'/f'{g}.npz') as a:
  keys=a['keys'];counts=a['counts'];bounds=a['bounds'];v=a['entries'];bs=[v[bounds[e]:bounds[e+1]].reshape(counts[k[3]],counts[k[4]]) for e,k in enumerate(keys)]
 return keys,counts,bs
def energies(keys,counts,H,S,grids):
 out={};minS=float('inf');minGap=float('inf')
 for n in grids:
  totals=[];valences=[]
  for i,j in itertools.product(range(n),repeat=2):
   k=np.array([i/n,j/n,0]);h,he=assemble(keys,counts,H,k,True);s,se=assemble(keys,counts,[linalg.block_diag(b,b) for b in S],k,True)
   # Lowest 281 bands include both occupied ranges and the first conduction band.
   vals=linalg.eigvalsh(h,s,subset_by_index=[0,280],driver='gvx',check_finite=False);assert len(vals)==281 and np.isfinite(vals).all();totals.append(vals[:280].sum());valences.append(vals[112:280].sum());minGap=min(minGap,float(vals[280]-vals[279]))
  out[n]=dict(all_occupied=float(np.mean(totals)),valence=float(np.mean(valences)))
 return out,minGap
def write_rows(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['structure_id','geometry','source','band_range','first_band','last_band','k_grid','energy_eV']);w.writeheader();w.writerows(rows)
def task(source,items,grids,dest,pilot=False):
 start=time.time();dest.mkdir(parents=True,exist_ok=True);scratch=None;monitor=None;reservation=None;result=dict(source=source,pilot=pilot,passed=False,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),structure_ids=[a['id'] for a in items]);rows=[]
 try:
  resources=json.loads((C/'step2-resources.json').read_text()) if (C/'step2-resources.json').exists() else {};reserve=resources.get('per_source',{}).get(source,{}).get('scratch_reserve_bytes',8*2**30)
  reservation=Reservation(reserve,dest);scratch=Path(tempfile.mkdtemp(prefix='cri3-exchange-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));reservation.start(scratch);monitor=Monitor(scratch)
  with zipfile.ZipFile(geom.GRAPH) as z:records=[record(z,a['index']) for a in items]
  paths={}
  if source!='DFT':
   model=next(m for m in json.loads((C/'models.json').read_text()) if m['id']==source);mp=Path(model['source']);runtime=scratch/'model';runtime.mkdir()
   for name in ['train.toml','variables.json']:shutil.copy2(mp/name,runtime/name)
   for kind in ['params','states']:
    p=mp/kind/'best.pytree'/f'epoch_{model["epoch"]}';shutil.copytree(p,runtime/kind/'best.pytree'/p.name)
   d=scratch/'inference';d.mkdir();ids=[a['id'] for a in items]
   with np.load(C/'graph-meta.npz',allow_pickle=True) as a:meta={k:a[k] for k in a.files}
   geom.write_graph(d/'inputs/graph/exchange.infer-HwithM.memory.npz',meta,records,ids)
   cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['system'].update(device='cpu',float_type='fp64');cfg['model'].update(model_dir=str(runtime),load_model_epoch=model['epoch'],diffusion_iterations=model['diffusion_iterations']);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']='exchange';cfg['data']['dataloader']['batch_size']=1;cfg['data']['dataloader']['edge_budget']=8192;(d/'inputs/.jax_jit_cache').mkdir();(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(mode='normal',ids=ids,batches=[[i] for i in range(len(ids))]))
   env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'1','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(scratch),'XDG_CACHE_HOME':str(scratch/'cache'),'MPLCONFIGDIR':str(scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'JAX_COMPILATION_CACHE_MAX_SIZE':str(2*2**30),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code')}
   with (dest/'inference.log').open('w') as f:subprocess.run([PYTHON,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
   runtimecheck=json.loads((d/'runtime.json').read_text());assert runtimecheck['success'] and runtimecheck['x64'] and all('cpu' in s.lower() for s in runtimecheck['devices']);result['inference']=runtimecheck;shutil.copy2(d/'actual-batches.json',dest/'actual-batches.json');paths={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(paths)==set(ids)
   if pilot and source==json.loads((C/'models.json').read_text())[0]['id']:
    audit=E/'audit-one-structure';audit.mkdir(exist_ok=True);shutil.copy2(paths[ids[0]],audit/'hamiltonian_pred.h5');save(audit/'receipt.json',dict(source=source,structure_id=ids[0],job_id=os.environ['SLURM_JOB_ID'],raw_structure_count=1))
  monitor.sample();mingap=float('inf')
  for rec,item in zip(records,items):
   g=item['id'].split('_')[0];skeys,counts,sblocks=overlap(g);lookup={tuple(k):b for k,b in zip(skeys,sblocks)};keys=rec['edge_key'];assert set(lookup)=={tuple(k) for k in keys};S=[lookup[tuple(k)] for k in keys]
   if source=='DFT':H=decode_graph_labels(rec['label'],rec['shape_mask'],keys,counts)
   else:
    with h5py.File(paths[item['id']]) as h:
     pairs=h['atom_pairs'][()];v=h['entries'][()];b=h['chunk_boundaries'][()];sh=h['chunk_shapes'][()];lookupH={tuple(k):v[b[e]:b[e+1]].reshape(sh[e]).astype(complex) for e,k in enumerate(pairs)}
    assert set(lookupH)=={tuple(k) for k in keys};H=[lookupH[tuple(k)] for k in keys]
   vals,gap=energies(keys,counts,H,S,grids);mingap=min(mingap,gap)
   for n,values in vals.items():
    for kind,v in values.items():rows.append(dict(structure_id=item['id'],geometry=g,source=source,band_range=kind,first_band=1 if kind=='all_occupied' else 113,last_band=280,k_grid=f'{n}x{n}x1',energy_eV=v))
   if source!='DFT':paths[item['id']].unlink() # Only this task's regenerable model H, after both band sums.
   print('ENERGY',source,item['id'],flush=True)
  write_rows(dest/'energies.csv',rows);result.update(passed=True,minimum_direct_gap_eV=mingap)
 except Exception as ex:result.update(error=repr(ex),traceback=traceback.format_exc());traceback.print_exc()
 finally:
  if monitor:monitor.close()
  if reservation:
   if monitor:reservation.peak=max(reservation.peak,monitor.disk)
   reservation.close()
  result.update(elapsed_seconds=time.time()-start,peak_RSS_bytes=monitor.rss if monitor else 0,peak_scratch_bytes=monitor.disk if monitor else 0,scratch_removed=scratch is not None)
  if scratch:shutil.rmtree(scratch)
  save(dest/'receipt.json',result)
 if not result['passed']:raise RuntimeError(result['error'])
def pilot():
 initialize();groups=json.loads((C/'groups.json').read_text());chosen=[]
 for items in groups.values():
  chosen+=items
  if len(chosen)>=20:break
 chosen=chosen[:20];save(C/'convergence-structures.json',chosen)
 for source in ['DFT']+[m['id'] for m in json.loads((C/'models.json').read_text())]:task(source,chosen,[6,9],E/'pilot-band'/source,True)
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='array':
  a=json.loads((C/'step2-tasks.json').read_text())[int(os.environ['SLURM_ARRAY_TASK_ID'])];task(a['source'],a['items'],[a['grid']],E/'tasks'/('band-'+str(a['index'])))
