import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
import sys,json,csv,io,zipfile,tomllib,importlib.util,shutil,time,fcntl,tempfile,threading,subprocess,socket,ast,itertools,signal,math
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/smoothness-robustness-20261014-v1';C=E/'control';OLD=R/'experiments/smoothness-figure-20261013-v1';HOP=R/'experiments/smoothness-hopping-bands-20261014-v1'
os.environ['MPLCONFIGDIR']=str(C/'mpl')
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import storage_slim as st
st.BASE=E;st.CACHE=C/'unused-cache';slim=st
load=lambda p:json.loads(Path(p).read_text());save=st.save
from evaluation.smoothness.inputs import graph_fields,npy,npy_bytes
from evaluation.directional_benchmark_inputs import to_cartesian,from_cartesian

def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def reuse(path,names):
 # Execute unchanged function/class bodies with this experiment's globals.
 for node in ast.parse(Path(path).read_text()).body:
  if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),globals())
reuse(OLD/'control/workflow.py',['graph_build'])
reuse(HOP/'control/workflow.py',['tree_bytes','shell_ids','selection','LocalTask'])
reuse(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py',['Reservation'])
reuse(HOP/'control/analyze.py',['transform','summary','scalar','label'])
energy=module('original_energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')
os.environ.update(OMP_NUM_THREADS='4',MPLCONFIGDIR=str(C/'mpl'))
# The reused selection reads OLD; redirect its load of scan-definition only.
_original_load=load
ACTIVE={}
def load(p):
 if Path(p)==OLD/'control/scan-definition.json' and ACTIVE:return ACTIVE
 return _original_load(p)

def csvout(p,rr):
 fields=list(dict.fromkeys(k for r in rr for k in r));Path(p).parent.mkdir(parents=True,exist_ok=True)
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)

def activate(mat,d):
 global ACTIVE
 ACTIVE={mat:d};save(C/'scan-definition-unused.json',{}) if False else None
 # graph_build expects C/scan-definition.json; use a private namespace with load closure.
 ns=dict(globals());ns['load']=lambda p:{mat:d} if Path(p)==C/'scan-definition.json' else load(p)
 fn=__import__('types').FunctionType(graph_build.__code__,ns);return fn

def definition(base,z,ix,sid,atom,axis):
 d=dict(base);m=npy(z,f'{ix}:magmom.npy').astype(np.float64);lat=npy(z,f'{ix}:lattice.npy').reshape(3,3);v=to_cartesian(m)[atom];u=v/np.linalg.norm(v);a=lat[{'a':0,'b':1,'c':2}[axis]];t=a-np.dot(a,u)*u;fallback=False
 if np.linalg.norm(t)/np.linalg.norm(a)<1e-8:
  assert axis=='c';axis='b';a=lat[1];t=a-np.dot(a,u)*u;fallback=True
 assert np.linalg.norm(t)/np.linalg.norm(a)>=1e-8;t/=np.linalg.norm(t)
 d.update(structure_id=str(sid),source_graph_index=int(ix),target_atom_0based=int(atom),base_magmom=m.tolist(),original_cartesian_muB=v.tolist(),plane_radial_unit=u.tolist(),plane_tangent_unit=t.tolist(),plane_axis=axis,c_parallel_fallback_to_b=fallback,plane=f'u 与晶格 {axis} 轴在垂直于 u 平面内的分量张成大圆')
 return d

def prepare():
 assert not (E/'preservation-check.json').exists()
 sels=load(OLD/'control/figure-selections-v3.json');allmodels=load(OLD/'control/models.json');models=[next(m for m in allmodels if m['id']==mid) for mat in ['CrI3','NiBr2'] for mid in sels[mat]['floor_crossings']];save(C/'models.json',models)
 defs=load(OLD/'control/scan-definition.json');scans={};edges={};protected=set();refs={};oldtasks=load(OLD/'control/tasks.json');htasks=load(HOP/'control/tasks.json')
 for mat,base in defs.items():
  split=load(base['split']);protected.update([Path(base['source_graph']),Path(base['split'])]);ss=[]
  with zipfile.ZipFile(base['source_graph']) as z:
   ids=list(map(str,npy(z,'__info__:all_structure_id.npy')));lookup={s:i for i,s in enumerate(ids)}
   ss.append(definition(base,z,base['source_graph_index'],base['structure_id'],base['target_atom_0based'],'c'))
   # Natural numeric structure order, then smallest eligible magnetic atom index.
   key=lambda s:tuple(int(v) for v in s.split('_'))
   for subset,count in [('validation',2),('train',1)]:
    sk=next(k for k in split if (k in ['val','valid','validation','validate'] if subset=='validation' else k=='train'))
    chosen=0
    for sid in sorted(map(str,split[sk]),key=key):
     if sid==base['structure_id'] or sid not in lookup:continue
     ix=lookup[sid];x=npy(z,f'{ix}:x.npy');mom=npy(z,f'{ix}:magmom.npy');atoms=np.flatnonzero((x==base['element_Z'])&(mom[:,0]!=0)&(mom[:,1]>0));atoms=[int(a) for a in atoms if a!=base['target_atom_0based']]
     if not atoms:continue
     d=definition(base,z,ix,sid,atoms[0],'a');d['dataset_subset']=subset;ss.append(d);chosen+=1
     if chosen==count:break
    assert chosen==count
  scans[mat]=ss
  for si,d in enumerate([base]+ss):
   activate(mat,d);edges[f'{mat}:{si}']=selection(mat,cap=1)
 global ACTIVE
 ACTIVE={};save(C/'scans.json',scans);save(C/'edge-selection.json',edges)
 for m in models:
  src=Path(m['source']);protected.update([src/'train.toml',src/'variables.json',Path(m['mae_source'])])
  for kind in ['params','states']:protected.update(p for p in (src/f'{kind}/best.pytree/epoch_{m["epoch"]}').rglob('*') if p.is_file())
  omi=next(i for i,v in enumerate(allmodels) if v['id']==m['id']);hmi=next(i for i,v in enumerate(load(HOP/'control/models.json')) if v['id']==m['id']);ref={}
  for angle in range(360):
   ti=next(i for i,t in enumerate(oldtasks) if t['model_index']==omi and any(k=='direction' and a==angle for k,a,v in t['points']));p=OLD/'tasks'/f'{ti:04d}'/f'{defs[m["material"]]["structure_id"]}__direction-{angle:03}.npz'
   hi=next(i for i,t in enumerate(htasks) if t['model_index']==hmi and angle in t['angles']);q=HOP/'tasks'/f'{hi:04d}'/p.name
   assert p.is_file() and q.is_file();protected.update([p,q]);ref[str(angle)]={'onsite':str(p),'hopping':str(q)}
  refs[m['id']]=ref
 for root in [OLD,HOP]:
  protected.update(p for p in root.glob('*') if p.is_file());protected.update(p for p in (root/'control').glob('*') if p.is_file() and p.suffix in ['.json','.csv','.py'])
 save(C/'references.json',refs)
 save(E/'preservation-check.json',dict(start={str(p):st.sha(p) for p in sorted(protected)},end=None,unchanged=None))
 save(C/'space-estimate.json',dict(local_initial_reserve_bytes=8*2**30,share_limit_bytes=5*2**30))
 save(C/'jobs-before.json',dict(squeue=subprocess.check_output(['squeue','-u','lws','-o','%i %j %T %N'],text=True)))
 print([(mat,[(d['structure_id'],d['target_atom_0based'],d['plane_axis'],d.get('dataset_subset','original')) for d in ds]) for mat,ds in scans.items()],flush=True)
 (E/'scan-definition.md').write_text('结构编号按下划线分隔的整数元组升序；验证集取前两个、训练集取第一个不同于旧结构且有可用磁性原子的结构。每个新结构取最小的、不同于旧原子编号的磁性原子编号（从零开始）。不读预测结果做选择。平行判定为投影长度/轴长度 < 1e-8。边选择和0.20 Å壳层定义直接复用旧补充实验，远壳层按图顺序每层1条。\n'+json.dumps({mat:[{k:d.get(k) for k in ['structure_id','target_atom_0based','plane_axis','dataset_subset','c_parallel_fallback_to_b']} for d in ds] for mat,ds in scans.items()},ensure_ascii=False,indent=2)+'\n')

def extract(path,context,geom):
 import h5py
 sel=context['selection'];scratch=Path(context['scratch']);dest=scratch/'extracted';dest.mkdir(exist_ok=True);angle=int(path.parent.name.rsplit('-',1)[1]);started=time.time()
 raw=dict(path=str(path),state_id=path.parent.name,name=path.name,bytes=path.stat().st_size,sha256=st.sha(path))
 with h5py.File(path,'r') as h:
  assert h['entries'].dtype==np.complex128;keys=h['atom_pairs'][:];bounds=h['chunk_boundaries'][:];shapes=h['chunk_shapes'][:]
  blocks={f'edge_{v["edge_index"]:05d}':h['entries'][bounds[v['edge_index']]:bounds[v['edge_index']+1]].reshape(tuple(shapes[v['edge_index']])) for v in sel['selected']}
  for v in sel['selected']:assert keys[v['edge_index']].tolist()==v['key'] and list(blocks[f'edge_{v["edge_index"]:05d}'].shape)==v['shape']
 out=dict(blocks)
 if geom is not None:
  hb=energy.pc.read_hdf5_blocks(path,geom[0],geom[1]);ev,q=energy.eigens(hb,geom,verify=angle==context['angles'][0]);out['band_energy_eV']=np.array(float(ev[:,108:288].sum(1).mean()))
 peak=tree_bytes(scratch);target=dest/f'{angle:03d}.npz';np.savez_compressed(target,**out)
 with np.load(target) as z:
  for k,v in out.items():assert np.array_equal(z[k],v)
 raw.update(angle=angle,extraction_seconds=time.time()-started,local_bytes_before_delete=peak,finished=time.time());save(dest/f'{angle:03d}.json',raw)
 path.unlink()
 print('EXTRACTED',angle,'seconds',raw['extraction_seconds'],flush=True)

def run(mi,si=0,pilot=False):
 m=load(C/'models.json')[mi];mat=m['material'];d=load(OLD/'control/scan-definition.json')[mat] if pilot else load(C/'scans.json')[mat][si];sel=load(C/'edge-selection.json')[f'{mat}:{0 if pilot else si+1}'];angles=[0,1,90] if pilot else list(range(360));name=f'pilot-{mat}' if pilot else f'{mi:02d}-{si+1}';dest=E/('pilot' if pilot else 'tasks')/name
 estimate=load(C/'space-estimate.json');reserve=estimate.get('local_reserve_bytes',estimate['local_initial_reserve_bytes']);reg=E/'registrations'/name;reg.mkdir(parents=True,exist_ok=False);reservation=Reservation(reserve,reg);started=time.time()
 try:
  with LocalTask(name,dest,peak_bytes=reserve,storage_mode='stats-only') as t:
   reservation.start(t.scratch);graph,rr=activate(mat,d)(mat,[('direction',a,a) for a in angles],t.scratch);model=t.model(m['source'],m['epoch'],ensure_vr_focus=True)
   cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=m['diffusion_iterations']);cfg['system']['random_seed']=m['seed'];cfg['data']['graph']['graph_type']='HwithM' if mat=='CrI3' else 'HSwithM';cfg['data']['dataloader']['batch_size']=1
   save(t.scratch/'stream-context.json',dict(selection=sel,angles=angles,scratch=str(t.scratch),graph=str(graph)))
   inferstart=time.time();t.infer(cfg,graph,runner=lambda cp:['/share/lws/environments/deeph-xlafix/bin/python',str(C/'stream-infer.py'),'infer','--config',str(cp),'--receipt',str(t.scratch/'runtime.json')]);infersec=time.time()-inferstart
   local=t.scratch/'extracted';assert len(list(local.glob('*.npz')))==len(angles)
   raw=[load(local/f'{a:03d}.json') for a in angles];t.receipt['raw']=raw;reservation.peak=max(reservation.peak,tree_bytes(t.scratch),max(r['local_bytes_before_delete'] for r in raw))
   if pilot:
    refs=load(C/'references.json')[m['id']];checks=[]
    for a in angles:
     with np.load(local/f'{a:03d}.npz') as z,np.load(refs[str(a)]['onsite']) as oz,np.load(refs[str(a)]['hopping']) as hz:
      onsite=next(v for v in sel['selected'] if v['edge_type']=='onsite');err=float(abs(z[f'edge_{onsite["edge_index"]:05d}']-oz['onsite']).max());checks.append(dict(angle=a,kind='onsite',maximum_difference=err,passed=err<=1e-10))
      err=max(float(abs(z[f'edge_{v["edge_index"]:05d}']-hz[f'edge_{v["edge_index"]:05d}']).max()) for v in sel['selected'] if v['edge_type']!='onsite');checks.append(dict(angle=a,kind='hopping',maximum_difference=err,passed=err<=1e-10))
      if mat=='NiBr2':
       err=abs(float(z['band_energy_eV'])-float(hz['band_energy_eV']));checks.append(dict(angle=a,kind='band_energy_eV',maximum_difference=err,passed=err<=1e-10))
    save(dest/'pilot-check.json',dict(passed=all(c['passed'] for c in checks),checks=checks));assert all(c['passed'] for c in checks),checks
   else:decompose(local,dest,m,si,sel)
   graphbytes=graph.stat().st_size
   save(dest/'completion.json',dict(done=True,model=m['id'],scan=si+1,points=len(angles),local_peak_bytes=reservation.peak,inference_and_extraction_seconds=infersec,elapsed_seconds=time.time()-started,graph_bytes=graphbytes,point_timings=raw,share_added_bytes=tree_bytes(dest),raw_retained_on_share=False))
   t.receipt['manifest']=dict(records=rr);t.receipt['measured_local_peak_bytes']=reservation.peak;t.finish()
 finally:reservation.close()

def decompose(local,dest,m,si,sel):
 groups=[];amps={};onsite=None;be=[]
 raw={f'edge_{v["edge_index"]:05d}':[] for v in sel['selected']}
 for angle in range(360):
  with np.load(local/f'{angle:03d}.npz') as z:
   for key in raw:raw[key].append(z[key].copy())
   if m['material']=='NiBr2':be.append(float(z['band_energy_eV']))
 raw={key:np.stack(values) for key,values in raw.items()}
 for v in sel['selected']:
  key=f'edge_{v["edge_index"]:05d}';y=raw[key];real=np.stack([y.real.reshape(360,-1),y.imag.reshape(360,-1)],axis=-1);f,a,p,total=transform(real);amps[key]=np.sqrt(np.sum(a*a,axis=-1)).astype(np.float64)
  if v['edge_type']=='onsite':onsite=y
 np.savez_compressed(dest/'element-harmonics.npz',**amps,harmonic_order=np.arange(1,181),definition=np.array('quadrature sum of real and imaginary component amplitudes; amplitude squared/2 is complex element power except Nyquist amplitude squared'),unit=np.array('eV'))
 np.savez_compressed(dest/'onsite-audit.npz',onsite=onsite,angle_deg=np.arange(360),unit=np.array('eV'))
 for typ,shell in sorted(set((v['edge_type'],v['shell']) for v in sel['selected'])):
  vv=[v for v in sel['selected'] if v['edge_type']==typ and v['shell']==shell];ys=[]
  for v in vv:
   key=f'edge_{v["edge_index"]:05d}';y=raw[key].reshape(360,-1);ys.append(np.stack([y.real,y.imag],axis=-1))
  s=summary(np.concatenate(ys,axis=1));groups.append(dict(model=m['id'],material=m['material'],scan=si+1,edge_type=typ,shell=shell,edges=len(vv),high9_eV=s['high9'],high9_to_validation_mae=s['high9']/m['validation_mae'],floor_eV=s['floor'],floor_order=s['floor_hit'],platform20_40_eV=float(np.median(s['median'][19:40])),spectrum=s['median'].tolist()))
 save(dest/'group-summary.json',groups)
 if m['material']=='NiBr2':
  be=np.array(be);csvout(dest/'band-energy-curve.csv',[dict(angle_deg=a,band_energy_eV=float(v)) for a,v in enumerate(be)]);s=scalar(be);amp=s.pop('amp');tail=np.maximum.accumulate(amp[::-1])[::-1];floor75=float(np.quantile(amp[119:180],.75));hits=np.flatnonzero(tail<=floor75);s.update(floor_order=int(hits[0]+1) if len(hits) else None,spectrum=amp.tolist());save(dest/'energy-summary.json',s)

def submit(name,command,array=None,dependency=None):
 p=C/(name+'.sbatch');p.write_text(f'#!/bin/bash\n#SBATCH --job-name=robustness-{name}\n#SBATCH --partition=gpu\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=12:00:00\n#SBATCH --chdir={R}\n#SBATCH --output={C}/{name}-%A_%a.out\n#SBATCH --error={C}/{name}-%A_%a.err\n'+(f'#SBATCH --array={array}\n' if array else '')+'set -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg\n'+command+'\n')
 subprocess.run(['bash','-n',str(p)],check=True);args=['sbatch','--parsable',f'--output={C}/{name}-%A_%a.out',f'--error={C}/{name}-%A_%a.err']+([f'--dependency=afterok:{dependency}'] if dependency else [])+[str(p)];return subprocess.check_output(args,text=True).strip().split(';')[0]

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='prepare':prepare()
 elif mode=='pilot':run(int(sys.argv[2]),pilot=True)
 elif mode=='run':i=int(sys.argv[2]);run(i//4,i%4)
 elif mode=='submit-pilots':
  jobs=[submit('pilot-'+mat,f'/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py pilot {mi}') for mat,mi in [('CrI3',0),('NiBr2',4)]];save(C/'pilot-submission.json',dict(jobs=jobs,cores=4,memory='16G',time='12:00:00',throttle=None));print(jobs)
