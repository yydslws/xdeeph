import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'),MPLBACKEND='Agg')
import sys,json,csv,io,zipfile,tomllib,importlib.util,shutil,time,fcntl,tempfile,threading,subprocess,socket,ast,itertools,signal,math,traceback,hashlib
from pathlib import Path
import numpy as np
import psutil
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/supercell-size-test-20261015-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python';GRAPH=Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
os.environ['MPLCONFIGDIR']=str(C/'mpl');sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2')]
import storage_slim as slim
slim.BASE=E;slim.CACHE=E/'control/unused-cache'
load=lambda p:json.loads(Path(p).read_text());save=slim.save
MODELS=load(C/'models.json')
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
energy=module('supercell_energy',R/'control/energy-validation-20261009-v1/analyze_energy.py')
# Same eigens solver/geometry/4x4 grid; replace only the fixed 936-band shape assertion for larger cells.
source=(R/'control/energy-validation-20261009-v1/analyze_energy.py').read_text()
for node in ast.parse(source).body:
 if isinstance(node,ast.FunctionDef) and node.name=='eigens':
  text=ast.get_source_segment(source,node).replace('values.shape==(16,936)','values.shape==(16,2*int(np.sum(g[1])))');exec(compile(text,'<supercell eigens>','exec'),energy.__dict__)
os.environ['OMP_NUM_THREADS']=os.environ.get('SLURM_CPUS_PER_TASK','8')
# Reuse the original disk reservation protocol/lock so concurrent old jobs' reservations remain respected.
source=(R/'experiments/onsite-weighted-retrain-20261013-v1/control/evaluate.py').read_text()
for node in ast.parse(source).body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in ['tree_bytes','Reservation']:exec(compile(ast.Module(body=[node],type_ignores=[]),'<Reservation>','exec'),globals())
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
def csvout(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def validation():
 s=load(MODELS[0]['split']);return sorted(s.get('validate',s.get('validation')))
def payload(z,i):return {n.split(':',1)[1][:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith(str(i)+':')}
def metadata(z):return {n[:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith('__')}
def write_graph(path,meta,records):
 path.parent.mkdir(parents=True,exist_ok=True);d=dict(meta);d['__num_graphs__']=np.array(len(records));d['__info__:structure_num']=np.array(len(records));d['__info__:all_structure_id']=np.array([str(a['structure_id']) for a in records]);d['__info__:node_num_list']=np.array([len(a['x']) for a in records]);d['__info__:edge_num_list']=np.array([len(a['edge_key']) for a in records]);d['__info__:dataset_name']=np.array(path.name.split('.infer-')[0]);d['__info__:dtype']=np.array('float64')
 for i,a in enumerate(records):
  for k,v in a.items():
   v=np.asarray(v)
   if k in ['magmom','lattice','pos','edge_attr']:v=v.astype(np.float64)
   d[f'{i}:{k}']=v
 np.savez(path,**d);return path

def tiled(a,dims):
 if tuple(dims)==(1,1):return dict(a),np.arange(len(a['edge_key'])),dict(multiplier=1,edge_geometry_max_error_A=0.,cutoff_enumeration_A=7.5,dft_block_filter='original 3x3 graph unchanged',edges=len(a['edge_key']),nodes=len(a['x']))
 dims=np.array([*dims,1]);lat=a['lattice'].reshape(3,3);pos=a['pos'];N=len(pos);cells=np.array(list(itertools.product(*(range(int(v)) for v in dims))));newlat=lat*dims[:,None];newpos=np.concatenate([pos+c@lat for c in cells]);lookup={tuple(k):i for i,k in enumerate(a['edge_key'])};keys=[];attrs=[];refs=[]
 cutoff=7.5
 bounds=np.ceil(cutoff*np.linalg.norm(np.linalg.inv(newlat),axis=0)).astype(int)+1
 for tr in itertools.product(*(range(-int(v),int(v)+1) for v in bounds)):
  disp=newpos[None]-newpos[:,None]+np.array(tr)@newlat
  for i,j in zip(*np.where(np.linalg.norm(disp,axis=2)<=cutoff+1e-8)):
   oldR=cells[j//N]-cells[i//N]+np.array(tr)*dims;pk=(*oldR,int(i%N),int(j%N))
   if pk not in lookup:continue
   keys.append((*tr,int(i),int(j)));attrs.append(np.r_[np.linalg.norm(disp[i,j]),disp[i,j]]);refs.append(lookup[pk])
 keys=np.array(keys,dtype=np.int64);attrs=np.array(attrs);refs=np.array(refs);nc=len(cells)
 assert len(keys)==nc*len(lookup) and np.all(np.bincount(refs,minlength=len(lookup))==nc)
 delta=float(np.max(abs(attrs-a['edge_attr'][refs])));assert delta<1e-8,delta
 out=dict(a,lattice=newlat[None],pos=newpos,x=np.tile(a['x'],nc),magmom=np.tile(a['magmom'].astype(float),(nc,1)),edge_key=keys,edge_index=keys[:,3:].T,edge_attr=attrs)
 for k in ['label','mask','shape_mask','overlap']:
  if k in a:out[k]=a[k][refs]
 return out,refs,dict(multiplier=nc,edge_geometry_max_error_A=delta,cutoff_enumeration_A=cutoff,dft_block_filter='edge_key membership in original 3x3 graph',edges=len(keys),nodes=len(newpos))

class LocalTask(slim.Task):
 def __exit__(self,typ,err,tb):
  for sig,handler in self.handlers.items():signal.signal(sig,handler)
  if typ or self.receipt.get('status')!='done':self.receipt.update(status='failed',reason=repr(err),node_local_scratch_preserved=str(self.scratch),source_hashes=self.hashes);save(self.dest/'receipt.json',self.receipt)
  return False
class Monitor:
 def __init__(self,scratch):self.scratch=scratch;self.peak_bytes=0;self.peak_rss=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def sample(self):
  self.peak_bytes=max(self.peak_bytes,tree_bytes(self.scratch));rss=0
  for proc in [psutil.Process()]+psutil.Process().children(recursive=True):
   try:rss+=proc.memory_info().rss
   except psutil.Error:pass
  self.peak_rss=max(self.peak_rss,rss)
 def run(self):
  while not self.stop.wait(1):self.sample()
 def close(self):self.sample();self.stop.set();self.thread.join()

def config(model,k):
 cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=MODEL['epoch'],diffusion_iterations=MODEL['diffusion_iterations']);cfg['system'].update(device='cpu',float_type='fp64',random_seed=42);cfg['data']['graph']['graph_type']='HSwithM' if MODEL['material']=='NiBr2' else 'HwithM';cfg['data']['dataloader']['batch_size']=k
 # Eight structures must really enter one batch; budget is a sampler constraint, not a normalization factor.
 if k>1:cfg['data']['dataloader']['edge_budget']=max(8192,k*8192)
 return cfg

def infer(t,model,meta,records,tag,k=1,inject=False,corrected=False,reference_rows=None):
 import tomli_w
 d=t.scratch/tag;d.mkdir(exist_ok=True);graph=write_graph(d/'inputs/graph'/f'{tag}.infer-{("HSwithM" if MODEL["material"]=="NiBr2" else "HwithM")}.memory.npz',meta,records)
 cfg=config(model,k);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag
 (d/'inputs/.jax_jit_cache').mkdir(exist_ok=True);cp=d/'config.toml';cp.write_text(tomli_w.dumps(cfg));options=dict(inject=inject,observe_batch=k>1,corrected=corrected,reference_rows=reference_rows or {},expected_magmoms={str(a['structure_id']):a['magmom'].astype(float).tolist() for a in records});save(d/'options.json',options)
 env=t.env();env.update(OMP_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'),MPLCONFIGDIR=str(t.scratch/'mpl'))
 if inject or k>1:command=[PY,str(C/'infer_runner.py'),str(cp),str(d/'runtime.json'),str(d/'options.json')]
 else:command=[PY,str(R/'control/se-taylor-wide-v1/infer_compressed.py'),'infer','--config',str(cp),'--receipt',str(d/'runtime.json')]
 begin=time.time()
 cached={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')}
 if not ((d/'runtime.json').exists() and set(cached)=={str(a['structure_id']) for a in records} and (not inject or (d/'norm-calls.json').exists())):
  with (d/'inference.log').open('w') as f:result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
  if result.returncode:
   (t.dest/(tag+'-inference.log')).write_text((d/'inference.log').read_text());raise subprocess.CalledProcessError(result.returncode,command)
 pred={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(pred)=={str(a['structure_id']) for a in records},(pred.keys(),[a['structure_id'] for a in records]);runtime=load(d/'runtime.json');assert runtime['jax_enable_x64'] and all('cpu' in v.lower() for v in runtime['devices'])
 log=dict(tag=tag,job_id=os.environ.get('SLURM_JOB_ID'),runtime=runtime,config=cfg,elapsed_seconds=time.time()-begin,output_structure_ids=list(pred),raw=[dict(structure_id=sid,bytes=p.stat().st_size,sha256=slim.sha(p)) for sid,p in pred.items()])
 calls=load(d/'norm-calls.json') if inject or k>1 else []
 if inject or k>1:
  actual=[r['structure_id'] for b in calls for r in b['actual_structures']];assert sorted(actual)==sorted(pred),(actual,pred.keys())
  log['norm_calls']=calls;log['batch_actual_sizes']=[len(b['actual_structures']) for b in calls]
  # The final partial batch is allowed; every complete group must have exactly k entries.
  assert all(n==k for n in log['batch_actual_sizes'][:-1]),log['batch_actual_sizes']
 save(t.dest/(tag+'-receipt.json'),log);(t.dest/(tag+'-inference.log')).write_text((d/'inference.log').read_text())
 t.receipt['model']=dict(source=MODEL['source'],epoch=MODEL['epoch']);t.receipt['configuration']=cfg;t.receipt['graph']=dict(path=str(graph),sha256=slim.sha(graph));t.receipt['runtime']=runtime;t.receipt['raw']=log['raw'];t.receipt['manifest']=dict(records=[dict(state_id=sid) for sid in pred])
 print('INFERENCE_DONE',tag,'seconds',log['elapsed_seconds'],flush=True)
 return graph,pred,calls,log

def read_blocks(graph,i,p):
 with zipfile.ZipFile(graph) as z:
  keys=rd(z,f'{i}:edge_key');x=rd(z,f'{i}:x');mapping=rd(z,'__info__:elements_orbital_map').item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in x]);common=int(rd(z,'__info__:common_orbital_num'));shape=rd(z,f'{i}:shape_mask');mask=rd(z,f'{i}:mask');label=energy.pc.decode_graph_labels(rd(z,f'{i}:label'),shape,keys,counts,common);valid=[v.real.astype(bool) for v in energy.pc.decode_graph_labels((shape&mask).astype(complex),shape,keys,counts,common)]
 blocks=energy.pc.read_hdf5_blocks(p,keys,counts);lookup={tuple(k):j for j,k in enumerate(keys)};herm=max(float(abs(b-blocks[lookup[(*(-k[:3]),k[4],k[3])]].conj().T).max()) for b,k in zip(blocks,keys))
 return blocks,keys,label,valid,herm

def hstats(blocks,keys,label,valid):
 rows={};err=[]
 for typ in ['onsite','hopping','all']:
  vals=[abs(p-l)[v] for p,l,v,k in zip(blocks,label,valid,keys) if typ=='all' or bool(np.all(k[:3]==0) and k[3]==k[4])==(typ=='onsite')]
  rows[typ+'_MAE_u_eV']=float(np.concatenate(vals).mean()*1e6)
 return rows

def spectral(graph,i,blocks,n):
 g=energy.geometry(graph,i);pred,q=energy.eigens(blocks,g,verify=True);dft,qd=energy.eigens(g[4],g,verify=True);occ=288*n;fermi=(dft[:,occ-1].max()+dft[:,occ].min())/2;near=abs(dft-fermi)<=3;delta=pred-dft;selected=abs(delta[near]);be=float((pred[:,108*n:288*n].sum(1).mean()-dft[:,108*n:288*n].sum(1).mean())*1000/(9*n))
 return dict(eigenvalue_MAE_meV=float(selected.mean()*1000),eigenvalue_max_error_meV=float(selected.max()*1000),band_energy_error_meV_per_Ni=be,band_energy_abs_error_meV_per_Ni=abs(be),DFT_gap_eV=float(dft[:,occ].min()-dft[:,occ-1].max()),prediction_gap_eV=float(pred[:,occ].min()-pred[:,occ-1].max()),selected_band_k_count=int(near.sum()),hermitian_k_max_abs_eV=q['maximum_H_nonhermitian_abs'])
def relative(blocks,reference,refs,valid=None):
 assert len(blocks)==len(refs)
 for block,j in zip(blocks,refs):assert block.shape==reference[j].shape,('edge mapping shape mismatch',block.shape,reference[j].shape,int(j))
 u=np.concatenate([reference[j][v] if valid is not None else reference[j].ravel() for j,v in zip(refs,valid if valid is not None else [None]*len(refs))]);v=np.concatenate([a[b] if valid is not None else a.ravel() for a,b in zip(blocks,valid if valid is not None else [None]*len(blocks))]);return float(np.linalg.norm(v-u)/np.linalg.norm(u))
def delete_raw(pred):
 for p in pred.values():
  assert p.is_relative_to(Path('/tmp'))
  for q in p.parent.glob('*.h5'):q.unlink()

def run_ab(t,model,meta,base,sid,cells=((1,1),(2,1),(2,2)),spectrum=True):
 rows=[];refs_norm=None;baselines={};injected={};timings=[]
 for dims in cells:
  cell={ (1,1):'3x3',(2,1):'6x3',(2,2):'6x6'}[tuple(dims)];a,refs,geo=tiled(base,dims);a['structure_id']=np.array(sid+'__'+cell)
  for corrected in [False,True]:
   tag=f'AB-v2-{sid}-{cell}-{int(corrected)}';graph,pred,calls,receipt=infer(t,model,meta,[a],tag,inject=corrected,corrected=corrected,reference_rows=refs_norm);p=pred[str(a['structure_id'])];blocks,keys,label,valid,herm=read_blocks(graph,0,p)
   if tuple(dims)==(1,1):
    if corrected:refs_norm={v['path']:v['rows'] for v in calls[0]['layers']};injected[cell]=blocks;diff=relative(blocks,baselines[cell],np.arange(len(blocks)));assert diff<=1e-12,('A0',MODEL['id'],sid,diff)
    else:baselines[cell]=blocks
   reference=injected['3x3'] if corrected else baselines['3x3'];diff=relative(blocks,reference,refs);row=dict(model=MODEL['id'],structure_id=sid,supercell=cell,corrected=corrected,**hstats(blocks,keys,label,valid),mapped_prediction_relative_difference=diff,hermitian_realspace_max_abs_eV=herm,**geo)
   if tuple(dims)==(1,1) and corrected:row['A0_relative_difference']=relative(blocks,baselines[cell],np.arange(len(blocks)))
   if spectrum:row.update(spectral(graph,0,blocks,int(np.prod(dims))))
   rows.append(row);csvout(t.dest/'AB.csv',rows);timings.append(dict(tag=tag,seconds=receipt['elapsed_seconds']))
   if corrected and diff>1e-6 and tuple(dims)!=(1,1):
    save(t.dest/(tag+'-row-diagnostic.json'),dict(reference_rows=refs_norm,calls=calls,geometry=geo,edge_difference=[dict(edge=i,reference_edge=int(refs[i]),relative=float(np.linalg.norm(b-reference[refs[i]])/max(np.linalg.norm(reference[refs[i]]),1e-300))) for i,b in enumerate(blocks)]))
   delete_raw(pred)
 return rows,refs_norm,timings

def setup(kind,index,reserve):
 global MODEL
 MODEL=MODELS[index];dest=E/('pilot' if kind=='pilot' else 'tasks')/(kind+f'-{index:03}');reg=E/'registrations'/dest.name;reg.mkdir(parents=True,exist_ok=True);reservation=Reservation(reserve,reg)
 if (dest/'receipt.json').exists():
  receipt=load(dest/'receipt.json');scratch=Path(receipt['scratch']);assert receipt['status']=='failed' and scratch.is_dir();t=LocalTask.__new__(LocalTask);t.id=dest.name;t.dest=dest;t.scratch=scratch;t.token=(scratch/'.owned-task').read_text();t.hashes=receipt.get('source_hashes',{p:h for p,h in load(C/'sha256-before.json').items() if p.startswith(MODEL['source']+'/')});t.policy=dict(mode='stats-only',models=[],structures=[]);t.model_id=MODEL['id'];t.receipt=receipt;t.receipt.update(status='running',resumed_from_failed_job=receipt['environment']['SLURM_JOB_ID']);t.__enter__();model=scratch/'runtime-model'
 else:
  t=LocalTask(dest.name,dest,peak_bytes=reserve,storage_mode='stats-only');t.__enter__();model=t.model(MODEL['source'],MODEL['epoch'],ensure_vr_focus=True)
 reservation.start(t.scratch);monitor=Monitor(t.scratch)
 return t,reservation,monitor,model

def finish(t,reservation,monitor,result):
 monitor.close();reservation.peak=max(reservation.peak,monitor.peak_bytes);result.update(local_peak_bytes=monitor.peak_bytes,peak_process_tree_rss_bytes=monitor.peak_rss,job_id=os.environ.get('SLURM_JOB_ID'),node=socket.gethostname());save(t.dest/'completion.json',result);t.receipt['measured_local_peak_bytes']=monitor.peak_bytes;t.finish();t.__exit__(None,None,None);reservation.close()

def pilot():
 started=time.time();t,res,mon,model=setup('pilot',2,8*2**30)
 try:
  with zipfile.ZipFile(GRAPH) as z:
   ids=list(map(str,rd(z,'__info__:all_structure_id')));meta=metadata(z);sid=validation()[0];base=payload(z,ids.index(sid));mixed=[payload(z,ids.index(s)) for s in validation()[:8]]
  rows,refs,times=run_ab(t,model,meta,base,sid)
  graph,pred,calls,receipt=infer(t,model,meta,mixed,'pilot-C8',k=8,inject=True,corrected=True,reference_rows=refs)
  assert receipt['batch_actual_sizes']==[8],receipt['batch_actual_sizes'];cr=[]
  for i,a in enumerate(mixed):
   sid=str(a['structure_id']);blocks,keys,label,valid,herm=read_blocks(graph,i,pred[sid]);cr.append(dict(model=MODEL['id'],structure_id=sid,k=8,corrected=True,**hstats(blocks,keys,label,valid),**spectral(graph,i,blocks,1)));delete_raw({sid:pred[sid]})
  csvout(t.dest/'C8.csv',cr);save(t.dest/'reference-rows.json',refs)
  finish(t,res,mon,dict(done=True,pilot_passed=True,model=MODEL['id'],elapsed_seconds=time.time()-started,reference_rows=refs,inference_timings=times+[dict(tag='C8',seconds=receipt['elapsed_seconds'])],coverage='A0, uncorrected and corrected 3x3/6x3/6x6, corrected mixed batch8, H and 4x4 eigens'))
 except BaseException as ex:
  mon.close();res.close();t.__exit__(type(ex),ex,ex.__traceback__);save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc(),scratch=str(t.scratch)));raise


def fm_graph(base,dims,direction,magnitude):
 """Enumerate new periodic neighbors; map each by primitive motif and integer displacement."""
 lat=base['lattice'].reshape(3,3);plat=lat.copy();plat[:2]/=3;inv=np.linalg.inv(plat);pos=base['pos'];groups=load(C/'preflight.json')['tiling_groups'];motifs=np.array([pos[g['atom_indices'][0]] for g in groups]);which=np.empty(len(pos),int);cell=np.empty((len(pos),3),int)
 for m,g in enumerate(groups):
  ix=g['atom_indices'];which[ix]=m;cell[ix]=np.rint((pos[ix]-motifs[m])@inv).astype(int)
 geom_lookup={};geom_members={}
 for e,key in enumerate(base['edge_key']):
  tr=cell[key[4]]-cell[key[3]]+key[:3]*np.array([3,3,1]);key2=(int(which[key[3]]),int(which[key[4]]),*map(int,tr));geom_lookup.setdefault(key2,e);geom_members.setdefault(key2,[]).append(e)
 assert all(len(v)==9 for v in geom_members.values()),{k:len(v) for k,v in geom_members.items() if len(v)!=9}
 dims=np.array([*dims,1]);cells=np.array(list(itertools.product(*(range(int(v)) for v in dims))));newlat=plat*dims[:,None];newpos=np.concatenate([motifs+c@plat for c in cells]);motif=np.tile(np.arange(3),len(cells));cellid=np.repeat(cells,3,axis=0);x=np.tile(np.array([base['x'][g['atom_indices'][0]] for g in groups]),len(cells));N=len(x);keys=[];attrs=[];refs=[];geomkeys=[]
 cutoff=7.5;bounds=np.ceil(cutoff*np.linalg.norm(np.linalg.inv(newlat),axis=0)).astype(int)+1
 for tr in itertools.product(*(range(-int(v),int(v)+1) for v in bounds)):
  disp=newpos[None]-newpos[:,None]+np.array(tr)@newlat
  for i,j in zip(*np.where(np.linalg.norm(disp,axis=2)<=cutoff+1e-8)):
   dcell=cellid[j]-cellid[i]+np.array(tr)*dims;gk=(int(motif[i]),int(motif[j]),*map(int,dcell))
   if gk not in geom_lookup:continue
   keys.append((*tr,int(i),int(j)));attrs.append(np.r_[np.linalg.norm(disp[i,j]),disp[i,j]]);refs.append(geom_lookup[gk]);geomkeys.append(gk)
 keys=np.array(keys,dtype=np.int64);attrs=np.array(attrs);refs=np.array(refs);assert len(keys)==117*int(np.prod(dims)),(len(keys),dims)
 assert np.max(abs(attrs-base['edge_attr'][refs]))<1e-8
 mag=np.zeros((N,4));ni=x==28;mag[ni,0]=1;mag[ni,1]=magnitude
 if direction=='x':mag[ni,2]=90
 elif direction=='spiral':
  # Plane spanned by direct a and Cartesian z, orthonormalized against z.
  aa=plat[0].copy();aa[2]=0;aa/=np.linalg.norm(aa);angle=2*np.pi*cellid[ni,0]/19;vec=np.sin(angle)[:,None]*aa+np.cos(angle)[:,None]*np.array([0.,0.,1.]);mag[ni,2]=np.rad2deg(np.arccos(np.clip(vec[:,2],-1,1)));mag[ni,3]=np.rad2deg(np.arctan2(vec[:,1],vec[:,0]))
 elif direction!='z':raise ValueError(direction)
 out=dict(base,lattice=newlat[None],pos=newpos,x=x,magmom=mag,edge_key=keys,edge_index=keys[:,3:].T,edge_attr=attrs)
 for k in ['label','mask','shape_mask','overlap']:out[k]=base[k][refs]
 audit=dict(dims=dims.tolist(),fixed_Ni_magnitude=magnitude,magnitude_policy='median over all Ni magnitudes in the 500 original structures; documented replacement for nonexistent fixed magnitude',other_elements_magnitude=0.,nodes=N,edges=len(keys),self_periodic_image_edges=int(np.sum((keys[:,3]==keys[:,4])&np.any(keys[:,:3]!=0,axis=1))),mapping_geometry_max_abs_error_A=float(abs(attrs-base['edge_attr'][refs]).max()),dft_reference=False,overlap_reference='geometry mapping from original graph')
 return out,[tuple(map(int,k)) for k in geomkeys],audit

def gamma(graph,blocks):
 from scipy import linalg
 with zipfile.ZipFile(graph) as z:
  keys=rd(z,'0:edge_key');x=rd(z,'0:x');mapping=rd(z,'__info__:elements_orbital_map').item();counts=np.array([sum(2*int(l)+1 for l in mapping[int(v)]) for v in x]);common=int(rd(z,'__info__:common_orbital_num'));sb=energy.pc.decode_spatial_overlap(rd(z,'0:overlap'),keys,counts,common);lat=rd(z,'0:lattice')
 hk,sk,quality=energy.pc.assemble_bloch(blocks,keys,counts,lat,np.zeros((1,3)),sb);ev=linalg.eigh(hk[0],sk[0],eigvals_only=True,check_finite=False);occ=32*int(np.sum(x==28));return ev,dict(Gamma_gap_eV=float(ev[occ]-ev[occ-1]),Gamma_highest_occupied_eV=float(ev[occ-1]),Gamma_lowest_unoccupied_eV=float(ev[occ]),Gamma_filling=occ)

def run_c(t,model,meta,records,entry,refs):
 k=entry['k'];corrected=entry['corrected'];tag=f'C-{entry["chunk"]:02}-k{k}-c{int(corrected)}';graph,pred,calls,receipt=infer(t,model,meta,records,tag,k=k,inject=corrected,corrected=corrected,reference_rows=refs);rows=[];normrows=[];formal_blocks={}
 for i,a in enumerate(records):
  sid=str(a['structure_id']);blocks,keys,label,valid,herm=read_blocks(graph,i,pred[sid]);actual=next(([r['structure_id'] for r in b['actual_structures']] for b in calls if sid in [r['structure_id'] for r in b['actual_structures']]),[sid])
  row=dict(model=MODEL['id'],structure_id=sid,k=k,corrected=corrected,actual_batch_structure_ids=json.dumps(actual),chunk=entry['chunk'],**hstats(blocks,keys,label,valid),**spectral(graph,i,blocks,1),hermitian_realspace_max_abs_eV=herm)
  if k==1:formal_blocks[sid]=blocks
  rows.append(row);csvout(t.dest/'C.csv',rows);delete_raw({sid:pred[sid]})
 if k==1:
  # Formal k=1 predictions above remain unmodified; a separate no-scaling diagnostic measures norm distributions.
  graph,pred,calls,receipt=infer(t,model,meta,records,tag+'-norm-diagnostic',k=1,inject=True,corrected=False,reference_rows=refs)
  for i,a in enumerate(records):
   sid=str(a['structure_id']);blocks,keys,label,valid,herm=read_blocks(graph,i,pred[sid]);diff=relative(blocks,formal_blocks[sid],np.arange(len(blocks)));assert diff<=1e-12,('C norm diagnostic vs formal',sid,diff);delete_raw({sid:pred[sid]})
  for batch in calls:
   assert len(batch['actual_structures'])==1
   sid=batch['actual_structures'][0]['structure_id']
   for layer in batch['layers']:
    for sector,value in layer['S_per_row'].items():normrows.append(dict(model=MODEL['id'],structure_id=sid,layer=layer['path'],time_reversal_group=sector,rows=layer['rows'],S_per_row=value))
  csvout(t.dest/'norm.csv',normrows)
 return rows,normrows

def run_d(t,model,meta,base,refs):
 rows=[]
 magnitude=load(C/'experiment-definition.json')['D_fixed_Ni_magnitude']
 for direction in ['z','x','spiral']:
  reference={False:None,True:None}
  for dims in ([(3,3),(4,4),(19,1)] if direction!='spiral' else [(19,1)]):
   a,gkeys,audit=fm_graph(base,dims,direction,magnitude);a['structure_id']=np.array(f'FM-{direction}-{dims[0]}x{dims[1]}');save(t.dest/(str(a['structure_id'])+'-construction.json'),audit)
   for corrected in [False,True]:
    tag=f'D-{direction}-{dims[0]}x{dims[1]}-c{int(corrected)}';graph,pred,calls,receipt=infer(t,model,meta,[a],tag,inject=True if corrected or direction=='spiral' else False,corrected=corrected,reference_rows=refs);blocks,keys,label,valid,herm=read_blocks(graph,0,pred[str(a['structure_id'])]);row=dict(model=MODEL['id'],configuration=direction,supercell=f'{dims[0]}x{dims[1]}',corrected=corrected,can_run=True,hermitian_realspace_max_abs_eV=herm,**audit)
    if direction!='spiral':
     if dims==(3,3):reference[corrected]={gk:b for gk,b in zip(gkeys,blocks)}
     refblocks=[reference[corrected][gk] for gk in gkeys];row['mapped_prediction_relative_difference']=relative(blocks,refblocks,np.arange(len(blocks)))
    else:
     row['norm_statistics']=json.dumps(calls[0]['layers']);ev,q=gamma(graph,blocks);row.update(q);csvout(t.dest/(tag+'-Gamma-eigenvalues.csv'),[dict(band_1based=i+1,eigenvalue_eV=float(v)) for i,v in enumerate(ev)])
    rows.append(row);csvout(t.dest/'D.csv',rows);delete_raw(pred)
 return rows

def run_cr(t,model):
 old=R/'experiments/batch-dependence-20261010';graphs=[old/'inputs/n1/graph/CrI3-batch-dependence-n1.infer-HwithM.memory.npz']+[next((old/'T8'/tag/'inputs/graph').glob('*.npz')) for tag in ['2x1x1','2x2x1']];rows=[];references={}
 for graph_source,cell in zip(graphs,['1x1x1','2x1x1','2x2x1']):
  with zipfile.ZipFile(graph_source) as z:a=payload(z,0);meta=metadata(z)
  refs=np.arange(len(a['edge_key'])) if cell=='1x1x1' else np.load(old/'T8'/cell/'primitive-edge-map.npy')
  for corrected in [False,True]:
   a['structure_id']=np.array('CrI3-'+cell);graph,pred,calls,receipt=infer(t,model,meta,[a],f'CrI3-{cell}-{int(corrected)}',inject=corrected,corrected=corrected,reference_rows={f'nn_main_net/nn_mag_tail/nn_joint_blocks/{i}/nn_edge_update/norm':1016 for i in range(3)});blocks,keys,label,valid,herm=read_blocks(graph,0,pred[str(a['structure_id'])])
   if cell=='1x1x1':references[corrected]=blocks
   row=dict(model=MODEL['id'],supercell=cell,corrected=corrected,mapped_prediction_relative_difference=relative(blocks,references[corrected],refs),hermitian_realspace_max_abs_eV=herm,**hstats(blocks,keys,label,valid));rows.append(row);csvout(t.dest/'CrI3.csv',rows);delete_raw(pred)
 return rows

def task(index):
 global MODEL
 started=time.time();entry=load(C/'tasks.json')[index];MODEL=MODELS[entry['model_index']] if entry['kind']!='CrI3' else load(C/'experiment-definition.json')['CrI3_model'];dest=E/'tasks'/f'{index:04}';dest.parent.mkdir(exist_ok=True);reg=E/'registrations'/f'{index:04}';reg.mkdir(parents=True,exist_ok=False);reserve=load(C/'formal-resources.json')['scratch_reserve_bytes'];reservation=Reservation(reserve,reg);t=LocalTask(f'{index:04}',dest,peak_bytes=reserve,storage_mode='stats-only');t.__enter__();reservation.start(t.scratch);monitor=Monitor(t.scratch)
 try:
  model=t.model(MODEL['source'],MODEL['epoch'],ensure_vr_focus=True);refs=load(E/'tasks'/f'{entry["model_index"]:04}'/'reference-rows.json') if entry['kind'] not in ['A0','CrI3'] else {}
  if entry['kind']=='CrI3':run_cr(t,model)
  else:
   with zipfile.ZipFile(GRAPH) as z:
    ids=list(map(str,rd(z,'__info__:all_structure_id')));meta=metadata(z);records=[payload(z,ids.index(sid)) for sid in entry['structures']]
   if entry['kind']=='A0':run_a0(t,model,meta,records)
   elif entry['kind']=='AB':run_ab(t,model,meta,records[0],entry['structures'][0])
   elif entry['kind']=='C':run_c(t,model,meta,records,entry,refs)
   elif entry['kind']=='D':run_d(t,model,meta,records[0],refs)
  finish(t,reservation,monitor,dict(done=True,entry=entry,elapsed_seconds=time.time()-started,model=MODEL['id']))
 except BaseException as ex:
  monitor.close();reservation.close();t.__exit__(type(ex),ex,ex.__traceback__);save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc(),scratch=str(t.scratch)));raise

def prepare_definition():
 vals=[]
 with zipfile.ZipFile(GRAPH) as z:
  ids=list(map(str,rd(z,'__info__:all_structure_id')))
  for i in range(len(ids)):
   x=rd(z,f'{i}:x');mag=rd(z,f'{i}:magmom');vals.extend(mag[x==28,1].astype(float))
  a=payload(z,ids.index(validation()[0]));lat=a['lattice'].reshape(3,3);pos=a['pos'];candidate=0;missing=[];lookup={tuple(k):i for i,k in enumerate(a['edge_key'])}
  for tr in itertools.product(range(-2,3),repeat=3):
   d=pos[None]-pos[:,None]+np.array(tr)@lat
   for i,j in zip(*np.where(np.linalg.norm(d,axis=2)<=7.5+1e-8)):
    candidate+=1
    if (*tr,int(i),int(j)) not in lookup:missing.append((*tr,int(i),int(j)))
  nonzero=np.any(a['label']!=0,axis=1)
  edgeaudit=dict(enumeration_cutoff_A=7.5,cutoff_evidence='train.toml model.advanced.basis_rmax = 7.5; original graph max edge 7.4030964 A. Historical graph-builder source is not decrypted or decompiled.',geometric_candidate_count=candidate,stored_edge_count=len(lookup),geometric_candidates_absent=len(missing),stored_edges_with_nonzero_DFT_H=int(nonzero.sum()),reconstruction_policy='enumerate <=7.5 A then exact original DFT graph edge-key membership. Do not assume that basis cutoff alone was the historical graph construction rule.',historical_cutoff_rule_fully_verified=False)
  save(C/'edge-rule-audit.json',edgeaudit)
 allmodels=load(R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json');cr=next(m for m in allmodels if m['id']=='CrI3-G160-long-seed42');assert Path(cr['source']).is_dir()
 definition=dict(user_override='直接启动，别管这堆破条件',validation_structure_order='lexicographic structure ID',validation=validation(),first_four=validation()[:4],D_fixed_Ni_magnitude=float(np.median(vals)),D_fixed_magnitude_policy='median of all 4500 Ni magnitudes in original 500 structures',CrI3_model=cr,edge_rule=edgeaudit,raw_storage='node-local only; statistics and receipts persisted; zero raw audit structures retained',max_concurrency=None,resource_multiplier=1.5)
 save(C/'experiment-definition.json',definition)
 tasks=[dict(kind='A0',model_index=mi,structures=validation()[:4]) for mi in range(4)]
 for mi in range(4):
  for sid in validation()[:4]:tasks.append(dict(kind='AB',model_index=mi,structures=[sid]))
  for chunk,start in enumerate(range(0,100,8)):
   structures=validation()[start:start+8]
   for k in [1,2,4,8]:
    for corrected in ([False] if k==1 else [False,True]):tasks.append(dict(kind='C',model_index=mi,structures=structures,chunk=chunk,k=k,corrected=corrected))
  tasks.append(dict(kind='D',model_index=mi,structures=validation()[:1]))
 tasks.append(dict(kind='CrI3',model_index=-1,structures=[]));save(C/'tasks.json',tasks)
 # No raw graphs or predictions are persisted; conservative bound includes all per-call logs/receipts and manifests.
 estimate=dict(share_upper_bytes=2*2**30,share_limit_bytes=20*2**30,task_count=len(tasks),raw_hamiltonian_on_share_bytes=0,statistics_only=True,upper_bound_components={'logs_and_receipts':1536*2**20,'hash_manifests_and_reports':512*2**20})
 save(C/'space-estimate.json',estimate);assert estimate['share_upper_bytes']<=20*2**30 or '--confirm-over-20gib' in sys.argv

METRICS=['onsite_MAE_u_eV','hopping_MAE_u_eV','all_MAE_u_eV','eigenvalue_MAE_meV','eigenvalue_max_error_meV','band_energy_abs_error_meV_per_Ni']
def aggregate():
 tasks=load(C/'tasks.json');a0=[];ab=[];mixed=[];norm=[];dd=[];cr=[];finished=[];failed=[]
 for i,entry in enumerate(tasks):
  d=E/'tasks'/f'{i:04}'
  if not (d/'completion.json').exists():failed.append(dict(task_index=i,entry=entry,failure=load(d/'failure.json') if (d/'failure.json').exists() else 'not completed'));continue
  finished.append(load(d/'completion.json'))
  for name,rows in [('A0.csv',a0),('AB.csv',ab),('C.csv',mixed),('norm.csv',norm),('D.csv',dd),('CrI3.csv',cr)]:
   if (d/name).exists():
    with (d/name).open() as f:rows.extend(list(csv.DictReader(f)))
 csvout(E/'A0-injection-check.csv',a0);csvout(E/'A-B-supercell.csv',ab);csvout(E/'C-mixed-batch.csv',mixed);csvout(E/'D-consistency.csv',dd);csvout(E/'CrI3-crosscheck.csv',cr);csvout(E/'C-norm-per-structure.csv',norm)
 normsummary=[]
 for m in MODELS:
  for layer in sorted({r['layer'] for r in norm if r['model']==m['id']}):
   for sector in 'EO':
    group=[r for r in norm if r['model']==m['id'] and r['layer']==layer and r['time_reversal_group']==sector];a=np.array([float(r['S_per_row']) for r in group]);normsummary.append(dict(model=m['id'],layer=layer,time_reversal_group=sector,structure_count=len(group),S_per_row_min=float(a.min()),S_per_row_median=float(np.median(a)),S_per_row_max=float(a.max())))
 csvout(E/'C-norm-statistics.csv',normsummary)
 # Place spiral norm statistics relative to each model/layer/E-O distribution; no precision claim.
 spiral=[]
 for r in dd:
  if r['configuration']!='spiral':continue
  for layer in json.loads(r['norm_statistics']):
   for sector,value in layer['S_per_row'].items():
    group=[float(v['S_per_row']) for v in norm if v['model']==r['model'] and v['layer']==layer['path'] and v['time_reversal_group']==sector]
    if group:spiral.append(dict(model=r['model'],corrected=r['corrected'],layer=layer['path'],time_reversal_group=sector,S_per_row=value,C_min=min(group),C_median=float(np.median(group)),C_max=max(group),C_percentile_weak=float(np.mean(np.array(group)<=value)*100),inside_C_range=min(group)<=value<=max(group)))
 csvout(E/'D-spiral-norm-position.csv',spiral)
 tableAB=[];tableC=[];bpass=[];cpass=[]
 for m in MODELS:
  mid=m['id']
  for correct in ['False','True']:
   for cell in ['3x3','6x3','6x6']:
    g=[r for r in ab if r['model']==mid and r['corrected']==correct and r['supercell']==cell]
    if g:
     row=dict(model=mid,supercell=cell,corrected=correct,count=len(g),**{metric:float((np.max if metric=='eigenvalue_max_error_meV' else np.mean)([float(r[metric]) for r in g])) for metric in METRICS},mapped_relative_max=max(float(r['mapped_prediction_relative_difference']) for r in g));tableAB.append(row)
  for k in [1,2,4,8]:
   for correct in (['False'] if k==1 else ['False','True']):
    g=[r for r in mixed if r['model']==mid and r['k']==str(k) and r['corrected']==correct]
    if not g:continue
    row=dict(model=mid,k=k,corrected=correct,count=len(g))
    for metric in METRICS:
     vals=[float(r[metric]) for r in g];row[metric+'_median']=float(np.median(vals));row[metric+'_max']=max(vals)
    base=[v for v in tableC if v['model']==mid and v['k']==1]
    if base:
     for metric in METRICS:row[metric+'_median_increase_fraction']=row[metric+'_median']/max(base[0][metric+'_median'],1e-300)-1
    tableC.append(row)
  checks=[]
  for sid in validation()[:4]:
   g=[r for r in ab if r['model']==mid and r['structure_id']==sid and r['corrected']=='True'];base=next((r for r in g if r['supercell']=='3x3'),None)
   if base:
    for r in g:
     if r['supercell']=='3x3':continue
     delta=abs(float(r['all_MAE_u_eV'])/float(base['all_MAE_u_eV'])-1);checks.append(dict(structure=sid,cell=r['supercell'],H_MAE_relative_change=delta,relative=float(r['mapped_prediction_relative_difference']),passed=delta<.01 and float(r['mapped_prediction_relative_difference'])<1e-6))
  bpass.append(dict(model=mid,passed=len(checks)==8 and all(v['passed'] for v in checks),checks=checks))
  k8=next((r for r in tableC if r['model']==mid and r['k']==8 and r['corrected']=='True'),None);cpass.append(dict(model=mid,passed=bool(k8 and k8['count']==100 and all(k8.get(metric+'_median_increase_fraction',1)<.1 for metric in METRICS)),increases={metric:k8.get(metric+'_median_increase_fraction') for metric in METRICS} if k8 else {}))
 csvout(E/'A-B-summary.csv',tableAB);csvout(E/'C-summary.csv',tableC)
 # Final read-only protection verification is performed in this CPU Slurm aggregation job.
 before=load(C/'sha256-before.json');after={p:slim.sha(p) for p in before};save(C/'sha256-final.json',after);changed=[p for p in before if before[p]!=after[p]];protection=dict(unchanged=not changed,file_count=len(before),changed=changed);save(C/'preservation-final.json',protection)
 status='complete' if not failed and not changed else 'incomplete';completion=dict(status=status,job_ids=load(C/'full-submission.json'),pilot_job_id=load(C/'pilot-submission.json')['job_id'],aggregation_job_id=os.environ.get('SLURM_JOB_ID'),tasks_expected=len(tasks),tasks_done=len(finished),failed_tasks=failed,task_elapsed_seconds_sum=sum(r['elapsed_seconds'] for r in finished),task_peak_scratch_bytes_max=max([r['local_peak_bytes'] for r in finished] or [0]),task_peak_process_tree_rss_bytes_max=max([r['peak_process_tree_rss_bytes'] for r in finished] or [0]),resources=load(C/'formal-resources.json'),sha256=protection,B_judgement=bpass,C_judgement=cpass,user_override=load(C/'continuation.json')['user_override'],raw_H_files_retained=0)
 completion['new_share_bytes']=tree_bytes(E);save(C/'task-completions.json',finished);save(E/'completion.json',completion)
 lines=['# 结论','']
 if tableAB:
  current=[r for r in tableAB if r['corrected']=='False' and r['supercell']!='3x3'];lo=min(r['all_MAE_u_eV'] for r in current);hi=max(r['all_MAE_u_eV'] for r in current);blo=min(r['eigenvalue_MAE_meV'] for r in current);bhi=max(r['eigenvalue_MAE_meV'] for r in current);lines.append(f'1. 不校正时，NiBr2 超胞 H MAE（按模型和胞平均四结构）为 {lo:.5g}–{hi:.5g} μeV，DFT 带隙中点 ±3 eV 内本征值 MAE 为 {blo:.5g}–{bhi:.5g} meV。')
 else:lines.append('1. 不校正大超胞误差：尚无完成数据。')
 lines.append('2. 分母校正：'+('四模型全部满足 B 判读标准。' if all(r['passed'] for r in bpass) else '未全部满足 B 判读标准，见 completion.json 逐结构检查及 A/B 主表。'))
 lines.append('3. 不同磁矩共用平均分母：'+('四模型 k=8 均满足各误差中位数增加 <10%。' if all(r['passed'] for r in cpass) else '并非四模型都满足 k=8 各误差中位数增加 <10%，见 C 主表。'))
 if failed:lines.extend(['',f'**任务未完成：{len(failed)}/{len(tasks)}。以上仅据已完成结果，不能视为完整实验结论。**'])
 lines+=['','## A/B 主表','','H MAE 按 shape_mask & mask 的复矩阵元绝对差计算；相对差用全部物理块的 Frobenius 范数。能带按同一超胞、同一 4×4 k 网格、同一排序带号比较，DFT 带隙中点 ±3 eV 选带。带能量为 108n+1 至 288n 条、折算每 Ni，主表报告其绝对误差。','', '|模型|胞|校正|结构数|H MAE μeV|onsite μeV|hopping μeV|本征值 MAE meV|本征值最大偏差 meV|带能量绝对误差 meV/Ni|映射相对差最大值|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in tableAB:lines.append(f'|{r["model"]}|{r["supercell"]}|{r["corrected"]}|{r["count"]}|{r["all_MAE_u_eV"]:.5g}|{r["onsite_MAE_u_eV"]:.5g}|{r["hopping_MAE_u_eV"]:.5g}|{r["eigenvalue_MAE_meV"]:.5g}|{r["eigenvalue_max_error_meV"]:.5g}|{r["band_energy_abs_error_meV_per_Ni"]:.5g}|{r["mapped_relative_max"]:.5g}|')
 lines+=['','A0：'+str(len(a0))+' 个结构完成 c=1 最终 H 比较；最大相对差 '+str(max([float(r['relative_difference']) for r in a0] or [float('inf')]))+'。','','CrI3 交叉检查：','','|胞|校正|映射相对差|','|---|---|---:|']
 for r in cr:lines.append(f'|{r["supercell"]}|{r["corrected"]}|{r["mapped_prediction_relative_difference"]}|')
 lines+=['','## C 主表','','每个误差报告“中位数 / 最大值”；校正 k=8 的中位数相对 k=1 增幅另见 C-summary.csv。最后不足 k 的 batch 按实际结构数记录，不补重复结构；每个 chunk 为固定顺序最多八结构，不跨 chunk 混合。','', '|模型|k|校正|结构数|onsite μeV|hopping μeV|本征值 MAE meV|本征值最大偏差 meV|带能量绝对误差 meV/Ni|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
 for r in tableC:lines.append('|'+ '|'.join([r['model'],str(r['k']),r['corrected'],str(r['count'])]+[f'{r[m+"_median"]:.5g} / {r[m+"_max"]:.5g}' for m in ['onsite_MAE_u_eV','hopping_MAE_u_eV','eigenvalue_MAE_meV','eigenvalue_max_error_meV','band_energy_abs_error_meV_per_Ni']])+'|')
 lines+=['','## D 主表','','|模型|磁构型|胞|校正|映射相对差|H 厄米残差 eV|Γ 带隙 eV|','|---|---|---|---|---:|---:|---:|']
 for r in dd:lines.append('|'+ '|'.join(str(r.get(k,'')) for k in ['model','configuration','supercell','corrected','mapped_prediction_relative_difference','hermitian_realspace_max_abs_eV','Gamma_gap_eV'])+'|')
 lines+=['','螺旋没有精确 H 参考，不评价精度；各层 E/O 的 S/行数相对 C 分布的位置见 D-spiral-norm-position.csv，Γ 全谱见各 D 任务的 Gamma-eigenvalues.csv。','','## 方法与执行','','用户已明确授权忽略磁矩大小变化的前置停止条件。A/B/C 使用原始磁矩；D 统一使用全部 500 结构的 Ni 磁矩大小中位数 '+str(load(C/'experiment-definition.json')['D_fixed_Ni_magnitude'])+'，其他元素设为零。几何相同与平铺核对结果保留在 control/preflight.json。构图按 7.5 Å 枚举并按原图 DFT 边集合过滤；历史构图源码未解密，边规则证据与局限见 control/edge-rule-audit.json。','','注入保持原始 _predict 函数及正式后处理，临时替换 TRLayerNorm 类 __call__，最终恢复；校正 c 仅由层输入形状与实测参考行数之比决定。A0 检查 ≤1e-12；k=1 的 C 输出走正式不注入路径，额外的无缩放捕获仅用于 S/行数统计并再次比较最终 H。','','B 有效：6×3、6×6 校正后的 H MAE 与 3×3 相差 <1%，且超胞映射相对差 <1e-6。C 可接受：k=8 校正后各误差中位数相对 k=1 增加 <10%。','','全部推理、分析为 CPU Slurm 作业，排除 qdd10nb24a01g1，无 GPU 申请，无训练。正式每任务资源按试点实测 ×1.5；数组无并发上限。原始 H5 只写本地磁盘，统计与校验后删除，仅保存统计与收据。未修改 HANDOFF、旧实验代码、模型、数据集、split 或其他作业。','','结束 SHA256：'+('全部一致。' if not changed else '发现差异，见 preservation-final.json。')]
 (E/'report.md').write_text('\n'.join(lines)+'\n');print('AGGREGATION_DONE',status,'completed',len(finished),'expected',len(tasks),flush=True)


def submit_formal():
 p=load(E/'pilot/pilot-002/completion.json');assert p['done'] and p['pilot_passed']
 if (C/'full-submission.json').exists():print('ALREADY_SUBMITTED',load(C/'full-submission.json'));return
 prepare_definition();mem=math.ceil(p['peak_process_tree_rss_bytes']*1.5/2**20);scratch=math.ceil(p['local_peak_bytes']*1.5);seconds=math.ceil(p['elapsed_seconds']*1.5);cores=math.ceil(8*1.5)
 resource=dict(pilot_accuracy_table_used=False,pilot_note='Pilot reference cell edge enumeration order differed from source; pilot used only for resource/A0/row-count measurements. Formal 3x3 now preserves original ordering and identity edge map.',cpus=cores,memory_MiB=mem,time_limit_seconds=seconds,scratch_reserve_bytes=scratch,pilot_elapsed_seconds=p['elapsed_seconds'],pilot_peak_process_tree_rss_bytes=p['peak_process_tree_rss_bytes'],pilot_scratch_peak_bytes=p['local_peak_bytes'],multiplier=1.5,rounding='ceil to integer CPU, MiB memory, seconds time, bytes scratch',raw_retained_on_share_bytes=0)
 save(C/'formal-resources.json',resource);tasks=load(C/'tasks.json');sb=C/'formal.sbatch';sb.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1\nexport OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"\ncd /share/lws/projects/xdeeph\nexec '+PY+' -B '+str(C/'workflow.py')+' task "$SLURM_ARRAY_TASK_ID"\n')
 # Explicit CLI output/error options override inherited SBATCH_* environment values.
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1',f'--cpus-per-task={cores}',f'--mem={mem}M',f'--time={math.ceil(seconds/60)}',f'--array=0-{len(tasks)-1}','--job-name=supercell-formal',f'--output={C}/formal-%A_%a.out',f'--error={C}/formal-%A_%a.err',str(sb)]
 a0args=[a if not a.startswith('--array=') else '--array=0-3' for a in args];a0args=[a if a!='--job-name=supercell-formal' else '--job-name=supercell-A0' for a in a0args];a0job=subprocess.check_output(a0args,text=True).strip().split(';')[0]
 args=[a if not a.startswith('--array=') else f'--array=4-{len(tasks)-1}' for a in args];args.insert(-1,f'--dependency=afterok:{a0job}');args.insert(-1,'--kill-on-invalid-dep=yes');job=subprocess.check_output(args,text=True).strip().split(';')[0];save(C/'full-submission.json',dict(A0_array_job_id=a0job,array_job_id=job,task_count=len(tasks),no_concurrency_limit=True,resources=resource,submission_args=args))
 agg=C/'aggregate.sbatch';agg.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1\ncd /share/lws/projects/xdeeph\nexec '+PY+' -B '+str(C/'workflow.py')+' aggregate\n');aggjob=subprocess.check_output(['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1',f'--cpus-per-task={cores}',f'--mem={mem}M',f'--time={math.ceil(seconds/60)}',f'--dependency=afterany:{job}','--job-name=supercell-aggregate',f'--output={C}/aggregate-%j.out',f'--error={C}/aggregate-%j.err',str(agg)],text=True).strip().split(';')[0];d=load(C/'full-submission.json');d['aggregation_job_id']=aggjob;save(C/'full-submission.json',d);save(E/'completion.json',dict(status='formal_submitted',pilot_job_id=p['job_id'],array_job_id=job,aggregation_job_id=aggjob,tasks=len(tasks),resources=resource));print('FORMAL_SUBMITTED',job,'AGGREGATE',aggjob,flush=True)

def run_a0(t,model,meta,records):
 graph,pred,calls,receipt=infer(t,model,meta,records,'A0-formal',k=1)
 formal={}
 for i,a in enumerate(records):
  sid=str(a['structure_id']);formal[sid]=read_blocks(graph,i,pred[sid])[0]
 delete_raw(pred)
 graph,pred,calls,receipt=infer(t,model,meta,records,'A0-c1-injected',k=1,inject=True,corrected=True)
 refs={v['path']:v['rows'] for v in calls[0]['layers']};rows=[]
 assert len(calls)==4
 for call in calls:assert {v['path']:v['rows'] for v in call['layers']}==refs
 for i,a in enumerate(records):
  sid=str(a['structure_id']);blocks=read_blocks(graph,i,pred[sid])[0];difference=relative(blocks,formal[sid],np.arange(len(blocks)));rows.append(dict(model=MODEL['id'],structure_id=sid,relative_difference=difference,passed=difference<=1e-12));csvout(t.dest/'A0.csv',rows)
 assert all(r['passed'] for r in rows),rows
 save(t.dest/'reference-rows.json',refs);delete_raw(pred)

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='pilot':pilot()
 elif mode=='task':task(int(sys.argv[2]))
 elif mode=='submit-formal':submit_formal()
 elif mode=='aggregate':aggregate()
 elif mode=='prepare-definition':prepare_definition()
