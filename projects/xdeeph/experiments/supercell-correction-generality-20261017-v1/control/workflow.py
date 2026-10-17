import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
import sys,json,hashlib,shutil,tempfile,subprocess,traceback,zipfile,importlib.util,socket,time,itertools,tomllib,csv
from pathlib import Path
import numpy as np,tomli_w,h5py
from archive import archive,migrate
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
spec=importlib.util.spec_from_file_location('oldworkflow',R/'experiments/supercell-size-test-20261015-v1/control/workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
MODELS=json.loads((C/'models.json').read_text());MATRIX=json.loads((C/'matrix.json').read_text());SHAPES=MATRIX['shapes']
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False));tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for a in iter(lambda:f.read(8*2**20),b''):h.update(a)
 return h.hexdigest()
def size(p):return sum(q.stat().st_size for q in p.rglob('*') if q.is_file())
def hashes(m):
 paths={Path(m['graph']),Path(m['split'])}
 src=Path(m['source'])
 for name in ['train.toml','variables.json']:paths.add(src/name)
 for kind in ['params','states']:
  paths.update(p for p in (src/kind/'best.pytree'/f'epoch_{m["epoch"]}').rglob('*') if p.is_file())
 for old in ['supercell-residual-source-20261015-v1','supercell-size-test-20261015-v1','cri3-nanotube-bands-paper-20261016-v1']:
  root=R/'experiments'/old;paths.update(p for p in (root/'control').glob('*.py'));paths.add(root/'report.md')
 paths.update(C.glob('*.py'));paths.add(C/'predeclared.md');paths.add(C/'matrix.json')
 return {str(p):sha(p) for p in sorted(paths) if p.is_file()}
def nononsite(a):
 k=a['edge_key'];return int(np.sum(~(np.all(k[:,:3]==0,axis=1)&(k[:,3]==k[:,4]))))
def tiled(a,S):
 # Lift each original edge through the integer quotient Z^2 / rows(S).
 S=np.asarray(S,dtype=int);det=int(round(np.linalg.det(S)));assert det>0
 inv=np.linalg.inv(S);cells=[]
 bound=int(np.abs(S).sum())+1
 for v in itertools.product(range(-bound,bound+1),repeat=2):
  f=np.asarray(v)@inv
  if np.all(f>=-1e-10) and np.all(f<1-1e-10):cells.append(v)
 assert len(cells)==det,(S,cells)
 cells=np.c_[np.asarray(cells),np.zeros(det,int)];T=np.eye(3,dtype=int);T[:2,:2]=S;ti=np.linalg.inv(T);lat=a['lattice'].reshape(3,3);N=len(a['x']);keys=[];refs=[]
 for ci,c in enumerate(cells):
  for e,k in enumerate(a['edge_key']):
   dest=c+k[:3];found=[]
   for cj,d in enumerate(cells):
    tr=(dest-d)@ti
    if np.max(abs(tr-np.rint(tr)))<1e-8:found.append((cj,np.rint(tr).astype(int)))
   assert len(found)==1
   cj,tr=found[0];keys.append((*tr,ci*N+k[3],cj*N+k[4]));refs.append(e)
 keys=np.asarray(keys,dtype=np.int64);refs=np.asarray(refs);pos=np.concatenate([a['pos']+c@lat for c in cells]);newlat=T@lat
 delta=pos[keys[:,4]]-pos[keys[:,3]]+keys[:,:3]@newlat;attrs=np.c_[np.linalg.norm(delta,axis=1),delta]
 assert np.max(abs(attrs-a['edge_attr'][refs]))<1e-8
 out=dict(a,lattice=newlat[None],pos=pos,x=np.tile(a['x'],det),magmom=np.tile(a['magmom'],(det,1)),edge_key=keys,edge_index=keys[:,3:].T,edge_attr=attrs)
 for k in ['label','mask','shape_mask','overlap']:
  if k in a:out[k]=a[k][refs]
 return out,refs
class Task:
 def __init__(self,m,phase):
  self.m=m;self.phase=phase;self.dest=E/phase/m['id'];self.dest.mkdir(parents=True,exist_ok=True);self.started=time.time();self.seq=0;self.rows=[];self.runs=[];self.deletions=[]
  migrate(m['id'])
  self.before=hashes(m);save(self.dest/'sha256-before.json',self.before)
  fs=json.loads(subprocess.check_output(['findmnt','-J','-T','/tmp','-o','SOURCE,FSTYPE']))['filesystems'][0];assert fs['fstype'] in ['ext4','xfs','btrfs'],fs
  assert shutil.disk_usage('/tmp').free>32*2**30,'insufficient node scratch'
  self.scratch=Path(tempfile.mkdtemp(prefix='generality-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));save(self.dest/'running.json',dict(scratch=str(self.scratch),node=socket.gethostname(),job=os.environ['SLURM_JOB_ID']))
  self.model=self.scratch/'model';self.model.mkdir();src=Path(m['source'])
  for k in ['train.toml','variables.json']:shutil.copy2(src/k,self.model/k)
  for k in ['params','states']:
   p=src/k/'best.pytree'/f'epoch_{m["epoch"]}'
   if p.exists():shutil.copytree(p,self.model/k/'best.pytree'/p.name)
  text=(self.model/'train.toml').read_text()
  if 'vr_focus_size' not in text:(self.model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
  w.MODEL=m;self.peak=0
 def infer(self,tag,records,meta,batches,mode='observe',reference=None,baseedges=None,audit_id=None,capacity=None):
  assert size(E)<20*2**30,'share cap reached'
  self.seq+=1;d=self.scratch/f'{self.seq:03}-{tag}';d.mkdir();gt='HSwithM' if self.m['material']=='NiBr2' else 'HwithM';ids=[str(a['structure_id']) for a in records]
  graph=w.write_graph(d/'inputs/graph'/f'{tag}.infer-{gt}.memory.npz',meta,records);cfg=w.config(self.model,capacity or max(map(len,batches)));cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag;cfg['data']['dataloader'].update(edge_budget=max(8192,2*sum(sorted([len(a['edge_key']) for a in records],reverse=True)[:max(map(len,batches))])),budget_structure_num=max(1024,len(records)))
  (d/'inputs/.jax_jit_cache').symlink_to(self.scratch/'jax-cache',target_is_directory=True);(self.scratch/'jax-cache').mkdir(exist_ok=True);(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',dict(mode=mode,ids=ids,batches=batches,base_edges=baseedges or [nononsite(a) for a in records],reference=reference or {},global_stats_only=tag=='train-calibration'))
  env={**os.environ,'TMPDIR':str(self.scratch),'XDG_CACHE_HOME':str(self.scratch/'cache'),'MPLCONFIGDIR':str(self.scratch/'mpl'),'JAX_COMPILATION_CACHE_DIR':str(self.scratch/'jax-cache'),'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES':'none','PYTHONPATH':str(R/'code')}
  log=self.dest/(tag+'.log');t=time.time()
  with log.open('w') as f:r=subprocess.run([PY,'-B',str(C/'infer_runner.py'),str(d)],env=env,stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'{tag} failed: {log}')
  runtime=json.loads((d/'runtime.json').read_text());assert runtime['success'] and runtime['x64'] and all('cpu' in x.lower() for x in runtime['devices'])
  calls=json.loads((d/'actual-batches.json').read_text());pred={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(pred)==set(ids)
  self.peak=max(self.peak,size(self.scratch));out={};raw=[]
  for i,sid in enumerate(ids):
   p=pred[sid]
   with h5py.File(p) as h:assert h['entries'].dtype==np.dtype('complex128'),h['entries'].dtype
   if tag!='train-calibration':out[sid]=w.read_blocks(graph,i,p)[:4]
   entry=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p),experiment=E.name,statistics_file=str(self.dest/(tag+'-receipt.json')))
   if audit_id and sid.split('__')[0]==audit_id:
    target=E/'audit'/self.m['id']/self.phase/(tag+'-'+sid+'.h5.xz')
    entry['retained']=archive(p,target)
   raw.append(entry)
  receipt=dict(tag=tag,seconds=time.time()-t,config=cfg,runtime=runtime,calls=calls,raw=raw);save(self.dest/(tag+'-receipt.json'),receipt);self.runs.append(dict(tag=tag,seconds=receipt['seconds']));self.deletions.extend(raw);save(self.dest/'deletion-manifest.json',self.deletions)
  # Only this invocation's generated graph/cache links/H are removed after statistics and hashes are durable.
  shutil.rmtree(d);print('DONE',self.m['id'],tag,round(time.time()-t,1),flush=True);return out,calls
 def close(self,ok,error=None):
  after=hashes(self.m);save(self.dest/'sha256-after.json',after);unchanged=after==self.before
  result=dict(status='complete' if ok and unchanged else 'failed',passed=ok and unchanged,error=error,sha256_unchanged=unchanged,cpu_only=True,fp64=True,complex128=True,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-self.started,peak_local_bytes=self.peak,share_bytes=size(E),runs=self.runs,scratch=str(self.scratch))
  save(self.dest/'completion.json',result)
  if ok and unchanged:shutil.rmtree(self.scratch)
def refmean(calls):
 return {l['path']:{s:float(np.mean([next(x for x in c['layers'] if x['path']==l['path'])['sectors'][s]['Qpad'] for c in calls])) for s in 'EO'} for l in calls[0]['layers']}
def refs_for(records,refs):
 return {p:{s:[refs[str(a['structure_id']).split('__')[0]][p][s] for a in records] for s in 'EO'} for p in next(iter(refs.values()))}
def run(index,phase):
 m=MODELS[index];t=Task(m,phase)
 try:
  selected=m['pilot_ids'] if phase=='pilot' else m['validation_ids']
  with zipfile.ZipFile(m['graph']) as z:
   ids=list(map(str,w.rd(z,'__info__:all_structure_id')));meta=w.metadata(z);bases={sid:w.payload(z,ids.index(sid)) for sid in selected}
  records=list(bases.values());normal,_=t.infer('formal',records,meta,[[i] for i in range(len(records))],'normal',audit_id=selected[0]);observed,calls=t.infer('observe',records,meta,[[i] for i in range(len(records))],audit_id=selected[0]);own={}
  for i,sid in enumerate(selected):
   diff=w.relative(observed[sid][0],normal[sid][0],np.arange(len(bases[sid]['edge_key'])));assert diff<=1e-12,(sid,diff)
   own[sid]=refmean([calls[i]])
  save(t.dest/'own-reference.json',dict(reference=own,calls=calls))
  references={'a':own}
  if phase!='pilot':
   with zipfile.ZipFile(m['graph']) as z:train=[w.payload(z,ids.index(sid)) for sid in m['train_ids']]
   # A single process with explicit bs=1 batches shares compiled kernels over all training structures.
   unused,tc=t.infer('train-calibration',train,meta,[[i] for i in range(len(train))]);del unused,train
   sub=[tc[m['train_ids'].index(s)] for s in m['train16_ids']];means={'b':refmean(sub),'c':refmean(tc)}
   save(t.dest/'training-reference.json',dict(train_ids=m['train_ids'],train16_ids=m['train16_ids'],means=means))
   references.update({name:{sid:r for sid in selected} for name,r in means.items()})
  if phase=='full' and m['id']=='NiBr2-G160-short':
   tails=['99','92','95','89'];tailrec=[bases[s] for s in tails];diagnostic=[]
   for name,mode in [('legacy','legacy'),('a','supercell'),('b','supercell'),('c','supercell')]:
    rr=refs_for(tailrec,references['a' if name=='legacy' else name]);pred,dc=t.infer('tail-'+name,tailrec,meta,[list(range(4))],mode,rr,[nononsite(bases[s]) for s in tails],capacity=8)
    for j,sid in enumerate(tails):
     stat=w.hstats(*pred[sid]);relative=w.relative(pred[sid][0],normal[sid][0],np.arange(len(bases[sid]['edge_key'])));layers=[];baseline=calls[selected.index(sid)]
     for l in dc[0]['layers']:
      bl=next(v for v in baseline['layers'] if v['path']==l['path'])
      for sec in 'EO':
       q=l['sectors'][sec];bq=bl['sectors'][sec];target=(q['Qreal']+q['Qpad'])/(q['real_rows']+q['padding_rows'])*1053 if mode=='legacy' else q['Qreal']/q['c_real']+float(np.mean(rr[l['path']][sec]));energy=q['per_structure_Qreal'][j];layers.append(dict(path=l['path'],sector=sec,real_rows=q['real_rows'],padding_rows=q['padding_rows'],c_real=q['c_real'],legacy_capacity_factor=(q['real_rows']+q['padding_rows'])/1053,input_Qreal_relative_difference=abs(energy-bq['Qreal'])/max(abs(bq['Qreal']),1e-280),effective_denominator_squared=target,baseline_denominator_squared=bq['Qreal']+bq['Qpad'],denominator_relative_difference=abs(target/(bq['Qreal']+bq['Qpad'])-1) if bq['Qreal']+bq['Qpad'] else 0))
     diagnostic.append(dict(model=m['id'],structure_id=sid,reference_source=name,H_relative_Frobenius=relative,**stat,layers=layers,first_denominator_deviation=next((l for l in layers if l['denominator_relative_difference']>1e-8),None),first_input_Qreal_deviation=next((l for l in layers if l['input_Qreal_relative_difference']>1e-8),None)))
    save(t.dest/'tail-diagnostic.json',diagnostic)
  allrec=[];mapping={};shapeindices={}
  for shape,S in SHAPES.items():
   shapeindices[shape]=[]
   for sid,base in bases.items():
    a,refs=tiled(base,S);a['structure_id']=np.array(sid+'__'+shape);shapeindices[shape].append(len(allrec));allrec.append(a);mapping[str(a['structure_id'])]=refs
  batches_by={'bs1':[[i] for i in range(len(allrec))]}
  if phase!='pilot':
   for k in [2,4,8]:batches_by['k'+str(k)]=[indices[j:j+k] for indices in shapeindices.values() for j in range(0,len(indices),k)]
   mixed=[]
   for j,sid in enumerate(selected):
    shape=list(SHAPES)[j%len(SHAPES)];mixed.append(shapeindices[shape][j])
   # Rotations make every (structure,shape) appear in a heterogeneous-size batch once.
   mixed=[]
   for rotation in range(len(SHAPES)):
    order=[shapeindices[list(SHAPES)[(j+rotation)%len(SHAPES)]][j] for j in range(len(selected))];mixed.extend([order[j:j+8] for j in range(0,len(order),8)])
   batches_by['mixed-size-k8']=mixed
  for source,refs in references.items():
   reference=refs_for(allrec,refs);be=[nononsite(bases[str(a['structure_id']).split('__')[0]]) for a in allrec]
   for composition,batches in batches_by.items():
    out,cc=t.infer(source+'-'+composition,allrec,meta,batches,'supercell',reference,be,selected[0])
    for a in allrec:
     key=str(a['structure_id']);sid,shape=key.split('__');blocks,keys,label,valid=out[key];rel=w.relative(blocks,normal[sid][0],mapping[key]);stats=w.hstats(blocks,keys,label,valid);baseline=w.hstats(*normal[sid]);delta=abs(stats['hopping_MAE_u_eV']/baseline['hopping_MAE_u_eV']-1)
     batchcall=next(c for c in cc if key in c['structure_ids']);idx=next(i for i,z in enumerate(allrec) if str(z['structure_id'])==key);det=round(np.linalg.det(SHAPES[shape]));origin=calls[selected.index(sid)];first=None
     for layer in batchcall['layers']:
      ol=next(l for l in origin['layers'] if l['path']==layer['path'])
      for sec in 'EO':
       q=layer['sectors'][sec];expected=ol['sectors'][sec]['Qreal'];got=q['per_structure_Qreal'][idx]/det
       deviation=abs(got-expected)/max(abs(expected),1e-280)
       if first is None and deviation>1e-8:first=dict(path=layer['path'],sector=sec,Qreal_relative_deviation=deviation)
     row=dict(model=m['id'],material=m['material'],structure_id=sid,shape=shape,reference_source=source,batch=composition,H_relative_Frobenius=rel,hopping_relative_MAE_change=delta,passed=rel<=1e-8 and delta<.01,actual_batch_ids=json.dumps(batchcall['structure_ids']),first_Qreal_deviation=json.dumps(first),**stats)
     t.rows.append(row)
    w.csvout(t.dest/'rows.csv',t.rows)
    if phase=='pilot' and m['material']=='NiBr2':
     old=list(csv.DictReader((R/'experiments/supercell-residual-source-20261015-v1/fix-check.csv').open()));checks=[]
     for r in t.rows:
      if r['shape'] not in ['d21','d22']:continue
      previous=next(x for x in old if x['model']==m['id'] and x['structure_id']==r['structure_id'] and x['cell']=={'d21':'6x3','d22':'6x6'}[r['shape']]);dr=abs(r['H_relative_Frobenius']-float(previous['relative_difference']));dm=abs(r['hopping_MAE_u_eV']-float(previous['hopping_MAE_u_eV']))*1e-6;checks.append(dict(structure_id=r['structure_id'],shape=r['shape'],relative_difference_delta=dr,hopping_MAE_delta_eV=dm,passed=dr<=1e-12 and dm<=1e-12))
     save(t.dest/'old-reproduction.json',checks);assert all(x['passed'] for x in checks),checks
  t.close(True)
 except BaseException as ex:
  save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()));t.close(False,repr(ex));raise
if __name__=='__main__':run(int(sys.argv[2]),sys.argv[1])
