import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
import sys,json,csv,io,zipfile,tomllib,importlib.util,shutil,time,fcntl,tempfile,threading,subprocess,socket,ast,itertools,signal
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/smoothness-hopping-bands-20261014-v1';C=E/'control';OLD=R/'experiments/smoothness-figure-20261013-v1'
os.environ['MPLCONFIGDIR']=str(C/'mpl')
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import storage_slim as st
load=lambda p:json.loads(Path(p).read_text());save=st.save

def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=module('original_scan',OLD/'control/workflow.py');st.BASE=E;st.CACHE=E/'control/unused-cache'
energy=module('original_energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')
os.environ.update(OMP_NUM_THREADS='4',MPLCONFIGDIR=str(C/'mpl'))
from evaluation.smoothness.inputs import npy

def csvout(p,rr):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def tree_bytes(p):
 total=0
 for directory,ds,fs in os.walk(p,followlinks=False):
  for n in fs:
   q=Path(directory,n)
   try:
    if not q.is_symlink():total+=q.stat().st_size
   except FileNotFoundError:pass
 return total
# Execute only these two definitions from the repaired Reservation, never its experiment initialization.
reservation_source=(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py').read_text()
for node in ast.parse(reservation_source).body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in ['tree_bytes','Reservation']:
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py'),'exec'),dict(globals(),slim=st),globals())
# Reservation method globals need the slim alias.
slim=st
class LocalTask(st.Task):
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':
   self.receipt.update(status='failed',reason=repr(err),node_local_scratch_preserved=str(self.scratch),source_hashes=self.hashes);save(self.dest/'receipt.json',self.receipt)
  return False

def shell_ids(values,tol=.2):
 ids=np.zeros(len(values),int);centers=[]
 for i in np.argsort(values,kind='stable'):
  if not centers or values[i]-centers[-1]>tol:centers.append(float(values[i]))
  ids[i]=len(centers)
 return ids,centers

def selection(mat,cap=5):
 d=load(OLD/'control/scan-definition.json')[mat];ix=d['source_graph_index'];atom=d['target_atom_0based']
 with zipfile.ZipFile(d['source_graph']) as z:
  has_s=f'{ix}:overlap.npy' in z.namelist()
  a={k:npy(z,f'{ix}:{k}.npy') for k in ['edge_key','edge_attr','pos','lattice','x']}
 keys=a['edge_key'];pos=a['pos'];lat=a['lattice'].reshape(3,3);x=a['x'];dist=a['edge_attr'][:,0]
 onsite=(keys[:,:3]==0).all(1)&(keys[:,3]==atom)&(keys[:,4]==atom)
 touching=(keys[:,3]==atom)|(keys[:,4]==atom);touching&=~onsite
 ts,tc=shell_ids(dist[touching]);touch_shell=dict(zip(np.flatnonzero(touching),ts))
 # Actual nearest neighbors include lattice image, not merely atom index.
 neighbors=set()
 for e in np.flatnonzero(touching):
  if touch_shell[e]!=1:continue
  k=keys[e]
  if k[3]==atom:neighbors.add((int(k[4]),*map(int,k[:3])))
  if k[4]==atom:neighbors.add((int(k[3]),*map(int,-k[:3])))
 translations=np.array(list(itertools.product(range(-2,3),repeat=3)))
 rr=[]
 for e,k in enumerate(keys):
  if not onsite[e] and dist[e]<1e-8:continue # Other onsite blocks are outside hopping scope.
  # Locate the closest periodic copy of the edge by midpoint, using actual lattice.
  midpoint=(pos[k[3]]+pos[k[4]]+k[:3]@lat)/2
  md=np.minimum(np.linalg.norm(pos[k[3]][None]+translations@lat-pos[atom],axis=1),np.linalg.norm(pos[k[4]][None]+(translations+k[:3])@lat-pos[atom],axis=1))
  radius=float(md.min());tr=translations[int(md.argmin())]
  first=any((int(k[4]),*(np.array(t[1:])+k[:3]).tolist()) in neighbors for t in neighbors if t[0]==k[3])
  typ='onsite' if onsite[e] else 'touching' if touching[e] else 'other'
  rr.append(dict(edge_index=int(e),key=k.astype(int).tolist(),atom_i=int(k[3]),atom_j=int(k[4]),element_i={24:'Cr',53:'I',28:'Ni',35:'Br'}[int(x[k[3]])],element_j={24:'Cr',53:'I',28:'Ni',35:'Br'}[int(x[k[4]])],distance_A=float(dist[e]),distance_to_rotated_atom_A=float(dist[e]) if touching[e] else radius,nearest_endpoint_image=tr.tolist(),edge_type=typ,first_neighbor_pair=bool(first),shell=int(touch_shell[e]) if touching[e] else 0,shape=[2*sum(2*l+1 for l in d['orbital_map'][str(x[k[3]])]),2*sum(2*l+1 for l in d['orbital_map'][str(x[k[4]])])]))
 others=[r for r in rr if r['edge_type']=='other'];ss,sc=shell_ids(np.array([r['distance_to_rotated_atom_A'] for r in others]))
 for r,s in zip(others,ss):r['shell']=int(s)
 selected=[r for r in rr if r['edge_type']!='other' or r['first_neighbor_pair']]
 for s in sorted(set(ss)):
  group=[r for r in others if r['shell']==s and not r['first_neighbor_pair']]
  selected+=group[:cap]
 selected.sort(key=lambda r:r['edge_index'])
 return dict(material=mat,has_overlap=has_s,selected=selected,actual_graph_edges=len(keys),nearest_neighbor_images=sorted(neighbors),touching_shell_distances_A=tc,other_shell_distances_A=sc,shell_tolerance_A=.2,other_cap_per_shell=cap,selection_policy='All directed touching edges; all directed edges connecting first-neighbor periodic images; up to 5 further directed edges per nearest-endpoint-distance shell, deterministic graph order. Shell grouping tolerance 0.20 Angstrom. Distance of other edge = nearest periodic endpoint to rotated atom; other onsite excluded. Both directions are retained when selected; complete spin blocks.',bytes_per_point=int(sum(np.prod(r['shape'])*16 for r in selected)))

def prepare():
 assert not (E/'preservation-check.json').exists()
 selections=load(OLD/'control/figure-selections-v3.json');allmodels=load(OLD/'control/models.json');models=[next(m for m in allmodels if m['id']==mid) for mat in ['CrI3','NiBr2'] for mid in selections[mat]['floor_crossings']]
 save(C/'models.json',models);defs=load(OLD/'control/scan-definition.json');save(C/'scan-definition.json',defs)
 edges={mat:selection(mat) for mat in defs};blocks=4*360*sum(d['bytes_per_point'] for d in edges.values())
 cap=5
 while blocks>5*2**30 and cap>1:
  cap-=1;edges={mat:selection(mat,cap) for mat in defs};blocks=4*360*sum(d['bytes_per_point'] for d in edges.values())
 assert blocks<=5*2**30
 save(C/'edge-selection.json',edges)
 tasks=[dict(model_index=mi,angles=list(range(start,start+30))) for mi in range(8) for start in range(0,360,30)];save(C/'tasks.json',tasks)
 oldtasks=load(OLD/'control/tasks.json');refs={};protected=set()
 for m in models:
  source=Path(m['source']);protected.update([source/'train.toml',source/'variables.json'])
  for kind in ['params','states']:protected.update(p for p in (source/f'{kind}/best.pytree/epoch_{m["epoch"]}').rglob('*') if p.is_file())
  omi=next(i for i,v in enumerate(allmodels) if v['id']==m['id']);refs[m['id']]={}
  for ti,t in enumerate(oldtasks):
   if t['model_index']!=omi:continue
   for kind,index,value in t['points']:
    if kind!='direction':continue
    p=OLD/'tasks'/f'{ti:04d}'/f'{defs[m["material"]]["structure_id"]}__direction-{index:03}.npz';assert p.is_file();protected.add(p);refs[m['id']][str(index)]=str(p)
 for d in defs.values():protected.update([Path(d['source_graph']),Path(d['split'])])
 save(C/'onsite-reference.json',refs)
 save(E/'preservation-check.json',dict(start={str(p):st.sha(p) for p in sorted(protected)},end=None,unchanged=None))
 eigen=4*360*16*936*8;upper=int(blocks*1.15+eigen*1.15+512*2**20)
 estimate=dict(block_bytes=blocks,eigenvalue_bytes=eigen,share_upper_bytes=upper,share_limit_bytes=20*2**30,block_limit_bytes=5*2**30,local_initial_reserve_bytes=6*2**30,full_hamiltonian_on_share_bytes=0)
 save(C/'space-estimate.json',estimate);assert upper<=20*2**30
 save(C/'jobs-before.json',dict(squeue=subprocess.check_output(['squeue','-u','lws','-o','%i %j %T %N'],text=True)))
 for mat,d in edges.items():
  counts={}
  for r in d['selected']:counts[f'{r["edge_type"]}:{r["shell"]}']=counts.get(f'{r["edge_type"]}:{r["shell"]}',0)+1
  print(mat,'S=',d['has_overlap'],'edges=',len(d['selected']),'counts=',counts,flush=True)
 print('SHARE_UPPER_GiB',upper/2**30,'BLOCK_GiB',blocks/2**30,flush=True)

def run(index,pilot=False):
 started=time.time();models=load(C/'models.json');entry=load(C/'tasks.json')[index];m=models[entry['model_index']];mat=m['material'];sel=load(C/'edge-selection.json')[mat];d=load(C/'scan-definition.json')[mat]
 angles=list(range(29))+[90] if pilot else entry['angles'];points=[('direction',i,i) for i in angles]
 if pilot:points=[('direct',0,0)]+points
 name=('pilot-'+mat) if pilot else f'{index:04d}';dest=E/('pilot' if pilot else 'tasks')/name
 regdest=E/'registrations'/name;regdest.mkdir(parents=True,exist_ok=False)
 estimate=load(C/'space-estimate.json');reserve=estimate.get('local_reserve_bytes',estimate['local_initial_reserve_bytes']);reservation=Reservation(reserve,regdest)
 admitted=time.time()
 try:
  with LocalTask(name,dest,peak_bytes=reserve,storage_mode='stats-only') as t:
   reservation.start(t.scratch);graph,rr=old.graph_build(mat,points,t.scratch);model=t.model(m['source'],m['epoch'],ensure_vr_focus=True)
   cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=m['diffusion_iterations']);cfg['system']['random_seed']=m['seed'];cfg['data']['graph']['graph_type']='HwithM' if mat=='CrI3' else 'HSwithM';cfg['data']['dataloader']['batch_size']=1
   pred=t.infer(cfg,graph);assert set(pred)=={r['state_id'] for r in rr};reservation.peak=max(reservation.peak,tree_bytes(t.scratch))
   geom=energy.geometry(graph) if sel['has_overlap'] else None
   import h5py
   refs=load(C/'onsite-reference.json')[m['id']];checks=[];direct=None;direct_energy=None
   for i,r in enumerate(rr):
    p=pred[r['state_id']]
    with h5py.File(p,'r') as h:
     assert h['entries'].dtype==np.complex128;keys=h['atom_pairs'][:];bounds=h['chunk_boundaries'][:];shapes=h['chunk_shapes'][:];entries=h['entries'][:]
     blocks={f'edge_{v["edge_index"]:05d}':entries[bounds[v['edge_index']]:bounds[v['edge_index']+1]].reshape(tuple(shapes[v['edge_index']])) for v in sel['selected']}
     for v in sel['selected']:assert keys[v['edge_index']].tolist()==v['key'] and list(blocks[f'edge_{v["edge_index"]:05d}'].shape)==v['shape']
    out=dict(blocks,angle_deg=np.array(r['index']),kind=np.array(r['kind']),unit=np.array('eV'))
    if geom is not None:
     hb=energy.pc.read_hdf5_blocks(p,geom[0],geom[1]);ev,q=energy.eigens(hb,geom,verify=i==0);be=float(ev[:,108:288].sum(1).mean())
     out.update(eigenvalues=ev,band_energy_eV=np.array(be),all_occupied_energy_eV=np.array(ev[:,:288].sum(1).mean()),highest_occupied_eV=np.array(ev[:,287].max()),lowest_unoccupied_eV=np.array(ev[:,288].min()),k_fractional=energy.POINTS)
    target=dest/(r['state_id']+'.npz');np.savez_compressed(target,**out)
    with np.load(target) as z:
     for k,v in out.items():assert np.array_equal(z[k],v)
    if pilot:
     if r['kind']=='direct':direct=blocks;direct_energy=be if geom is not None else None
     elif r['index'] in [0,1,90]:
      onsite=next(v for v in sel['selected'] if v['edge_type']=='onsite');onsite_key=f'edge_{onsite["edge_index"]:05d}'
      with np.load(refs[str(r['index'])]) as z:error=float(abs(z['onsite']-blocks[onsite_key]).max())
      checks.append(dict(check='onsite_vs_main',angle=r['index'],max_abs_eV=error,passed=error<=1e-10))
      if r['index']==0:
       error=max(float(abs(blocks[k]-direct[k]).max()) for k in blocks);checks.append(dict(check='zero_blocks_vs_direct',max_abs_eV=error,passed=error<=1e-10))
       if geom is not None:
        error=abs(be-direct_energy);checks.append(dict(check='zero_band_energy_vs_direct',max_abs_eV=error,passed=error<=1e-10))
    # This task's raw outputs are regenerable. Read-back verified, then unlink locally immediately.
    p.unlink()
    for extra in p.parent.glob('*.h5'):extra.unlink()
    print('EXTRACTED',m['id'],r['state_id'],flush=True)
   if pilot:save(dest/'pilot-check.json',dict(passed=all(v['passed'] for v in checks),checks=checks));assert all(v['passed'] for v in checks),checks
   save(dest/'completion.json',dict(done=True,model=m['id'],points=len(rr),angles=angles,local_peak_bytes=reservation.peak,elapsed_seconds=time.time()-admitted,total_elapsed_including_space_wait_seconds=time.time()-started,space_wait_seconds=admitted-started,share_added_bytes=tree_bytes(dest),has_overlap=sel['has_overlap'],band_energy_definition='Mean over same 16 k points of occupied valence bands 109-288 (180 states); total occupied 1-288 also retained separately',raw_retained_on_share=False))
   t.receipt['manifest']=dict(records=rr);t.receipt['measured_local_peak_bytes']=reservation.peak;t.finish()
 finally:reservation.close()

def submit(name,command,array=None,dependency=None):
 p=C/(name+'.sbatch');p.write_text(f'#!/bin/bash\n#SBATCH --job-name=hopping-bands-{name}\n#SBATCH --partition=gpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=24:00:00\n#SBATCH --output={C}/{name}-%A_%a.out\n#SBATCH --error={C}/{name}-%A_%a.err\n'+(f'#SBATCH --array={array}\n' if array else '')+'set -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg\n'+command+'\n')
 args=['sbatch','--parsable',f'--output={C}/{name}-%A_%a.out',f'--error={C}/{name}-%A_%a.err']+([f'--dependency=afterok:{dependency}'] if dependency else [])+[str(p)];return subprocess.check_output(args,text=True).strip().split(';')[0]

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='prepare':prepare()
 elif mode=='pilot':run(int(sys.argv[2]),True)
 elif mode=='run':run(int(sys.argv[2]))
 elif mode=='submit-pilots':
  jobs=[submit('pilot-'+mat,f'/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py pilot {i}') for mat,i in [('CrI3',0),('NiBr2',48)]];save(C/'pilot-submission.json',dict(jobs=jobs,cores=4,mem='16G',gpu_requested=False,throttle=None));print(jobs)
 elif mode=='submit-full':
  checks=[load(E/'pilot'/('pilot-'+mat)/'pilot-check.json') for mat in ['CrI3','NiBr2']];assert all(c['passed'] for c in checks)
  estimate=load(C/'space-estimate.json');peaks=[load(E/'pilot'/('pilot-'+mat)/'completion.json')['local_peak_bytes'] for mat in ['CrI3','NiBr2']];estimate['pilot_peaks_bytes']=peaks;estimate['local_reserve_bytes']=int(np.ceil(max(peaks)*1.5));save(C/'space-estimate.json',estimate)
  print('PRE_SUBMIT_SHARE_UPPER_GiB',estimate['share_upper_bytes']/2**30,flush=True);assert estimate['share_upper_bytes']<=20*2**30
  job=submit('scan',f'/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py run "$SLURM_ARRAY_TASK_ID"',array='0-95');save(C/'full-submission.json',dict(job=job,tasks=96,cores=4,mem='16G',gpu_requested=False,throttle=None));print(job)
