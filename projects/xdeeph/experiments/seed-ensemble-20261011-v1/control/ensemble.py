import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,tomllib,zipfile,importlib.util,itertools,contextlib,fcntl,shutil
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');D=R/'experiments/seed-ensemble-20261011-v1';C=D/'control';V=R/'control/storage-slim-20261011/v2';O=R/'results/summaries/basis-seeds-followup-20261010-v1'
sys.path[:0]=[str(V),str(R/'code')]
import storage_slim as st
st.BASE=D # Only redirect new destinations; reuse v2 inference/lifecycle unchanged.
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
wide=module('ensemble_wide',V/'wide-slim.py');w=wide.w
read,sha,save,write=st.json.loads,st.sha,st.save,st.write
def js(p):return json.loads(Path(p).read_text())
class Task(st.Task):
 def __exit__(self,typ,err,tb):
  # User requires no raw predictions on /share even on failure. Keep failed local scratch.
  if typ or self.receipt.get('status')!='done':
   for sig,handler in self.handlers.items():st.signal.signal(sig,handler)
   self.receipt.update(status='failed',reason=repr(err),source_hashes=self.hashes,failed_local_preserved=str(self.scratch));save(self.dest/'receipt.json',self.receipt);return False
  return super().__exit__(typ,err,tb)

def resolve(m):
 if 'source_model' in m:source=Path(m['source_model'])
 else:
  td=Path(m['training_directory']);completion=td/'completion.json'
  if completion.exists():
   q=js(completion);assert q['done'];source=Path(q['output'])/'model'
  else:
   # Training-dependency job can finish before existing finalizer writes its receipt.
   outs=list((td/'outputs').glob('*/model'));assert len(outs)==1
   source=outs[0];log=(source.parent/'deepx.log').read_text();assert 'Use-Best-Epoch' in log
   meta=js(td/'preparation.json');expected=meta.get('expected_final_epoch')
   if expected is not None:assert f'Epoch {expected} |' in log
 kind='best';eps=list((source/'params/best.pytree').glob('epoch_*'));assert len(eps)==1 and (eps[0]/'_CHECKPOINT_METADATA').exists()
 epoch=int(eps[0].name[6:]);assert m.get('epoch') in (None,epoch)
 return source,epoch

def selected_inputs(m):
 source,epoch=resolve(m);paths=[source/'train.toml',source/'variables.json']
 for kind in ['params','states']:paths.extend(p for p in (source/f'{kind}/best.pytree/epoch_{epoch}').rglob('*') if p.is_file())
 return paths

def prepare():
 plans=js(O/'models-plan.json');fresh=js(R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/models-plan.json');ret=js(R/'results/summaries/se-taylor-wide-v1/models-plan.json')
 models={m['id']:m for m in plans};models.update({m['id']:m for m in fresh if m['material']=='CrI3'})
 for m in ret:models[m['id']]=dict(m,source_model=m['model'],material='CrI3',kind='best')
 combos=[]
 for material,bases in [('NiBr2',['G96']),('CrI3',['G96','G128','G160','B12','B16','B20'])]:
  for basis,stage in itertools.product(bases,['short','long']):
   mm=[]
   for seed in [42,43,44]:
    mid=f'{material}-{basis}-{stage}'+('' if material=='NiBr2' and seed==42 else f'-seed{seed}');m=models[mid].copy();m['ensemble_seed']=seed;mm.append(m)
   sids=js(O/'NiBr2/protocol.json')['structures'] if material=='NiBr2' else js(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures']
   combos.append(dict(id=f'{material}-{basis}-{stage}',material=material,basis=basis,stage=stage,models=mm,structures=sids,training_dependency='18235' if material=='CrI3' and basis not in ['G128','G160'] else None))
 save(C/'plan.json',combos)
 paths=[R/'HANDOFF.md',R/'AGENTS.md',V/'storage_slim.py',V/'wide-slim.py',V/'mechanism-slim.py',V/'submit.py',V/'measured-sizes.json',O/'models-plan.json',R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/models-plan.json',R/'results/summaries/se-taylor-wide-v1/models-plan.json']
 for co in combos:
  for sid in co['structures']:
   mp=manifest(co,sid);paths.append(mp);inf=js(mp)
   paths.append(Path(inf['graph']) if Path(inf['graph']).exists() else Path(inf['source_graph']))
   for m in co['models']:
    old=oldcsv(co,m,sid)
    if old.exists():paths.append(old)
  for m in co['models']:
   if co['training_dependency'] and not Path(m.get('source_model','/missing')).exists():continue
   try:paths.extend(selected_inputs(m))
   except (AssertionError,FileNotFoundError):
    if not co['training_dependency']:raise
 for p in [O/'mechanism/first-order-inputs.json',O/'mechanism/reference.npz',O/'mechanism/DFT-training-occupied-eigenvalues.npy',*list((O/'mechanism/sensitivities').glob('*.npy'))]:paths.append(p)
 inf=js(O/'mechanism/first-order-inputs.json');paths.extend([Path(inf['graph']),Path(inf['source'])])
 hashes=st.protect(sorted(set(paths)));save(D/'preservation-check.json',dict(before=hashes,after={},all_unchanged=None,pending_training_checkpoints='hash immediately before first use after training completion; stored in task receipts'))
 save(C/'predeclared.json',dict(long_noise='long DTR ensemble/single geometric mean closer to 1/sqrt(3)=0.577 than short; short near1',R='independent residual vectors -> R ratio near0.577; shared residual -> less reduction',S='response should remain near1',physics='recompute J/eigenvalues from averaged H, never average J',tolerance_linearity_abs=1e-12,pilot='all single-seed direction statistics equal retained wide, field by field'))
 print('PREPARED',len(combos),len(hashes),flush=True)

def manifest(co,sid):
 return (O/'NiBr2/inputs'/sid/'manifest.json') if co['material']=='NiBr2' else R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/inputs'/sid/'manifest.json'
def oldcsv(co,m,sid):
 if co['material']=='NiBr2':return O/'NiBr2/jobs'/m['id']/sid/'direction-residuals.csv'
 entry=next(q for q in js(R/'results/summaries/se-taylor-wide-v1/all-jobs.json') if q['model']==m['id'] and q['structure_id']==sid)
 return Path(entry['directory'])/'direction-residuals.csv'

def infer_three(co,info,dest,peak=14*2**30):
 stack=contextlib.ExitStack();ts=[];preds=[]
 try:
  for m in co['models']:
   t=stack.enter_context(Task(co['id']+'-'+str(m['ensemble_seed']),dest/f'seed{m["ensemble_seed"]}',peak_bytes=peak,model_id=m['id']));ts.append(t)
   t.hashes.update(st.protect([R/'HANDOFF.md']))
   graph=Path(info['graph'])
   if not graph.exists():
    if not preds:
     gen=module('ensemble_ni_inputs',R/'control/basis-seeds-followup-20261010-v1/nibr2_full_inputs.py');gen.OUT=t.scratch/'generated'
     t.hashes.update(st.protect([info['source_graph']]));built=gen.build_graph((info['structure_id'],info['source_graph_index'],1.,Path(info['source_graph']),[]));assert built['records']==info['records'] and built['source_array_hashes']==info['source_array_hashes'];graph=Path(built['graph']);t.receipt['generated_input_manifest']=built
    else:graph=Path(ts[0].receipt['graph']['path'])
   source,epoch=resolve(m);train=tomllib.loads((source/'train.toml').read_text());assert train['data']['dataloader']['batch_size']==1
   model=t.model(source,epoch,'best',target_mode='best',ensure_vr_focus=True)
   template=R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml' if co['material']=='CrI3' else R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml'
   t.hashes.update(st.protect([template]));cfg=tomllib.loads(template.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=epoch,load_model_type='best');cfg['system']['random_seed']=m['ensemble_seed'];assert cfg['data']['dataloader']['batch_size']==1 and cfg['model']['diffusion_iterations']==2
   # Verify input float64 and same structure size as training.
   with zipfile.ZipFile(graph) as z:
    assert w.npy(z,'0:magmom.npy').dtype==np.float64
    nodes=len(w.npy(z,'0:x.npy'))
   assert nodes==(27 if co['material']=='NiBr2' else 32),(co['id'],nodes)
   p=t.infer(cfg,graph);assert set(p)=={r['state_id'] for r in info['records']};preds.append(p)
   t.receipt['manifest']=dict(records=info['records'],path=info.get('manifest_path'),definition=info.get('definition','wide'))
  return stack,ts,preds,graph
 except BaseException:
  stack.__exit__(*sys.exc_info());raise

def wide_one(index,sid,pilot=False):
 co=js(C/'plan.json')[index];dest=D/('pilot' if pilot else 'wide')/co['id']/sid;dest.mkdir(parents=True,exist_ok=False)
 mp=manifest(co,sid);info=js(mp);info['manifest_path']=str(mp)
 # Reserve all three raw outputs and local generation/cache. One ensemble task per node via flock.
 stack,ts,preds,graph=infer_three(co,info,dest)
 try:
  for t in ts:t.hashes.update(st.protect([mp]))
  with zipfile.ZipFile(graph) as z:ei,ea,ek,shape,mask=[w.npy(z,'0:'+f+'.npy') for f in ['edge_index','edge_attr','edge_key','shape_mask','mask']]
  can=w.partitions(ei,ea,ek)['full_canonical'];valid=shape&mask;records=info['records'];rows=[];checks=[];linearity=[]
  def load(k,r):
   a=w.masked(w.unpack(preds[k][r['state_id']],shape,ek),valid,can);assert a.dtype==np.complex128 and np.isfinite(a).all();return a
  zeros=[[load(k,r) for r in records if r['kind']=='zero'] for k in range(3)];avgzeros=[np.mean([zeros[k][j] for k in range(3)],axis=0) for j in range(3)];zs=zeros+[avgzeros]
  for atom,az in itertools.product(info['magnetic_atoms'],w.AZIMUTHS):
   rr=[r for r in records if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az];steps=np.array([r['sign']*r['absolute_step'] for r in rr]);samples=[np.stack([load(k,r) for r in rr]) for k in range(3)];samples.append(np.mean(samples,axis=0));resvec=[]
   for k in range(4):
    center=zs[k][0];noise=max(w.frobenius(z-center) for z in zs[k][1:]);se,res,response=w.taylor_residual(center,samples[k],steps);snr=w.signal_to_noise(response,noise,6)
    row=dict(model=co['models'][k]['id'] if k<3 else co['id']+'-ensemble',seed=co['models'][k]['ensemble_seed'] if k<3 else 'ensemble',structure_id=sid,atom=atom,azimuth_deg=az,residual=se,residual_norm=res,response_norm=response,zero_noise_norm=noise,SNR=snr,reliable=bool(snr>=10));rows.append(row)
    if pilot:
     design=np.column_stack([steps,steps**2,steps**3]);v=samples[k]-center;beta=np.linalg.lstsq(design,v,rcond=None)[0];resvec.append(v-design@beta)
   if pilot:
    delta=resvec[3]-np.mean(resvec[:3],axis=0);err=float(np.max(abs(delta)));assert err<=1e-12,err;linearity.append(dict(atom=atom,azimuth_deg=az,max_abs_error=err))
  if pilot:
   for k,m in enumerate(co['models']):
    old=oldcsv(co,m,sid);assert old.exists(),old;ts[k].hashes.update(st.protect([old]));prior=list(csv.DictReader(old.open()));new=[r for r in rows if r['seed']==m['ensemble_seed']];assert len(prior)==len(new)
    for a,b in zip(prior,new):
     for key in ['structure_id','atom','azimuth_deg','residual','residual_norm','response_norm','zero_noise_norm','SNR','reliable']:
      av=a[key];bv=b[key]
      equal=(float(av)==float(bv)) if key not in ['structure_id','reliable'] else str(av)==str(bv)
      checks.append(dict(model=m['id'],structure_id=sid,atom=b['atom'],azimuth_deg=b['azimuth_deg'],field=key,old=av,new=bv,equal=equal));assert equal,(co['id'],key,av,bv)
   write(dest/'pilot-comparison.csv',checks);write(dest/'linearity.csv',linearity);save(dest/'pilot-pass.json',dict(done=True,all_fields_equal=True,comparisons=len(checks),max_linearity_abs_error=max(x['max_abs_error'] for x in linearity)))
  write(dest/'direction-residuals.csv',rows)
  # Finish later seeds first because their graphs may reference the first scratch.
  for k in reversed(range(3)):
   write(ts[k].dest/'direction-residuals.csv',[r for r in rows if r['seed']==co['models'][k]['ensemble_seed']]);save(ts[k].dest/'completion.json',dict(done=True));ts[k].finish()
  save(dest/'completion.json',dict(done=True,combination=co['id'],structure_id=sid,pilot=pilot));stack.close()
 except BaseException:
  stack.__exit__(*sys.exc_info());raise
 print('WIDE_DONE',co['id'],sid,pilot,flush=True)


def mechanism(index):
 co=js(C/'plan.json')[index];assert co['material']=='NiBr2';dest=D/'mechanism'/co['id'];dest.mkdir(parents=True,exist_ok=False)
 mm=module('ensemble_mechanism',V/'mechanism-slim.py');inp=js(mm.M/'first-order-inputs.json');ids=inp['train'];info=dict(graph=inp['graph'],records=[dict(state_id=s,source_id=s,kind='training') for s in ids],manifest_path=str(mm.M/'first-order-inputs.json'),definition='all300 Huber direction-only valence109-288,16kpoints')
 stack,ts,preds,graph=infer_three(co,info,dest,peak=20*2**30)
 try:
  import h5py
  avgdir=ts[0].scratch/'averaged-h';avgdir.mkdir();avg={}
  summaries=[]
  for k,pred in enumerate(preds+[avg]):
   label=str([42,43,44,'ensemble'][k]);mm.initialize_prediction({s:str(p) for s,p in pred.items()});rr=[]
   for ti,sid in enumerate(ids):
    if k==3:
     p=avgdir/(sid+'.h5');shutil.copy2(preds[0][sid],p)
     with h5py.File(p,'r+') as f:
      value=f['entries'][:];assert value.dtype==np.complex128
      for ki in [1,2]:
       with h5py.File(preds[ki][sid]) as src:
        for field in ['atom_pairs','chunk_boundaries','chunk_shapes']:assert np.array_equal(f[field][:],src[field][:])
        value+=src['entries'][:]
      f['entries'][:]=value/3
     mm.PRED[sid]=str(p)
    rr.append(mm.prediction_one(ti))
    if k==3:p.unlink() # newly generated, fully reduced averaged H only

   with np.load(mm.M/'reference.npz') as z:x=z['X'];dft=z['dft']
   pe=np.array([q['energies'] for q in rr]);parts=np.array([q['parts'] for q in rr]);beta,_,_=mm.regress(x,np.column_stack([dft[:,2],pe[:,2]]),huber=True);j=-beta[0,0]/27
   total=parts.sum(1);b,a,inf=mm.regress(x,total[:,None],huber=True);res=total-(x@b[0,:,0]+a[0,0]);weights=np.minimum(1,mm.DELTA*inf['scale'][0][0]/np.maximum(abs(res),1e-30));design=np.column_stack([np.ones(300),x]);sw=np.sqrt(weights);shared=np.linalg.lstsq(design*sw[:,None],parts*sw[:,None],rcond=None)[0];contrib=-shared[1]/27;assert abs(contrib.sum()-(-b[0,0,0]/27))<1e-8
   row=dict(combination=co['id'],seed=label,J13_ratio=float(j[1]/j[0]),DFT_J13=float(j[0]),model_J13=float(j[1]),Br_onsite_gap=float(contrib[2]),Ni_onsite_gap=float(contrib[0]+contrib[1]),J_definition='train300 Huber all direction-only valence109-288');summaries.append(row)
   np.savez_compressed(dest/('statistics-'+label+'.npz'),structures=np.array(ids),energies=pe,parts=parts,shared_weights=weights)
  write(dest/'physics.csv',summaries)
  for k in reversed(range(3)):
   t=ts[k];t.hashes.update(st.protect([mm.M/'first-order-inputs.json',mm.M/'reference.npz',mm.M/'DFT-training-occupied-eigenvalues.npy',*list((mm.M/'sensitivities').glob('*.npy'))]));write(t.dest/'physics.csv',[summaries[k]]);t.finish()
  save(dest/'completion.json',dict(done=True));stack.close()
 except BaseException:stack.__exit__(*sys.exc_info());raise
 print('PHYSICS_DONE',co['id'],flush=True)

if __name__=='__main__':
 action=sys.argv[1]
 if action=='prepare':prepare()
 elif action=='wide':wide_one(int(sys.argv[2]),sys.argv[3],len(sys.argv)>4 and sys.argv[4]=='pilot')
 elif action=='mechanism':mechanism(int(sys.argv[2]))
