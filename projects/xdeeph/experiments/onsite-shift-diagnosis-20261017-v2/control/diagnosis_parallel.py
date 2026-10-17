"""Additive v2 workflow. Import v1 code without modifying its source tree."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,zipfile,tomllib,time,tempfile,importlib.util
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';V=R/'experiments/onsite-shift-correction-20261017-v1'
sys.path[:0]=[str(C),str(V/'control/deps'),str(V/'control')]
import pipeline as p
import learn as learn
import numpy as np
from scipy import linalg
import h5py
from direction import extra,GROUPS
from protect import sha
spec=importlib.util.spec_from_file_location('v1final',V/'control/finalize.py');oldfinal=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldfinal)
# v1 functions now write exclusively beneath the new experiment.
p.E=E;p.C=C;p.slim.BASE=E
# The Slurm task owns one bound CPU; inference must not spawn OMP workers.
_task_env=p.LocalTask.env
def _single_cpu_env(self):
 env=_task_env(self);env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
 return env
p.LocalTask.env=_single_cpu_env
load=p.load;save=p.save
MS=load(V/'control/models.json')
def dest(m):return E/'models'/m['id']
def rows(m,kind):
 ids=load(m['split'])['train' if kind=='train' else 'validate']
 return ids

def dataset(m,kind):
 """Reuse compact v1 labels; regenerate only input geometry/direction features."""
 out=dest(m)/kind;out.mkdir(parents=True,exist_ok=True)
 protect=p.Protection(out/'protection');protect.add(p.GRAPHS[m['material']],m['split'])
 ids=rows(m,kind)
 if kind!='train':raise ValueError('validation labels require new inference')
 xx=[];yy=[];cats=[];gg=[];slots=[];geoms=[]
 with zipfile.ZipFile(p.GRAPHS[m['material']]) as z:
  lookup={str(s):i for i,s in enumerate(p.rd(z,'__info__:all_structure_id'))}
  for sid in ids:
   source=V/'models'/m['id']/'train'/f'{sid}.npz';protect.add(source)
   with np.load(source) as a:X=a['X'];y=a['y'];category=a['categories'].astype(str)
   rec={key:p.rd(z,f'{lookup[sid]}:{key}') for key in ['x','pos','lattice','magmom','edge_key']}
   atoms=[]
   for key in rec['edge_key']:
    if np.all(key[:3]==0) and key[3]==key[4]:
     atom=int(key[3]);atoms.extend([atom]*(2 if rec['x'][atom]==53 else 1))
   assert len(atoms)==len(y)
   expected=np.array([{28:'Ni_d',35:'Br_p',24:'Cr_d',53:'I_s'}[int(rec['x'][a])] for a in atoms])
   for j in range(1,len(expected)):
    if atoms[j]==atoms[j-1] and rec['x'][atoms[j]]==53:expected[j]='I_p'
   assert np.array_equal(expected,category),('onsite label/input order mismatch',sid,expected,category)
   if m['material']=='NiBr2':
    X=np.c_[X,extra(rec,atoms)];mask=category=='Ni_d';X=X[mask];y=y[mask];category=category[mask];atoms=np.array(atoms)[mask]
   xx.append(X);yy.append(y);cats.extend(category);gg.extend([sid]*len(y));geoms.extend([sid.split('_')[0]]*len(y));slots.extend([f'{a}:{c}' for a,c in zip(atoms,category)])
 X=np.concatenate(xx);y=np.concatenate(yy);groups=np.array(gg);geometry=np.array(geoms);slots=np.array(slots);categories=np.array(cats)
 original=y.copy();means=np.zeros_like(y)
 if m['material']=='CrI3':
  keys=np.char.add(np.char.add(geometry,':'),slots)
  for key in np.unique(keys):
   mask=keys==key;means[mask]=y[mask].mean()
  y-=means;groups=geometry
 np.savez_compressed(dest(m)/'train.npz',X=X,y=y,categories=categories,groups=groups,geometry=geometry,slots=slots,original_y=original,geometric_means=means,feature_groups_json=np.array(json.dumps(GROUPS if m['material']=='NiBr2' else {})))
 # With category-specific means removed, between/within components are orthogonal.
 variance={}
 for cat in np.unique(categories):
  mask=categories==cat;total=float(np.var(original[mask]));between=float(np.var(means[mask]));within=float(np.var(y[mask]));variance[cat]=dict(total=total,between=between,within=within,between_fraction=between/total if total else None,within_fraction=within/total if total else None)
 save(dest(m)/'train-variance.json',variance);protect.finish()

def learning(m):
 dataset(m,'train');out=dest(m)/'learning';out.mkdir(parents=True,exist_ok=True)
 mon=p.Monitor(out);passed=False
 try:
  scratch=Path(tempfile.mkdtemp(prefix='onsite-v2-learn-',dir='/tmp'));os.environ['JOBLIB_TEMP_FOLDER']=str(scratch)
  learn.fit(dest(m)/'train.npz',out);passed=True
 finally:mon.close(out/'resources.json',passed)
 # Empty joblib scratch only; no scientific data generated there.
 scratch.rmdir();save(out/'completion.json',dict(done=True,train_only=True,grouping='geometry' if m['material']=='CrI3' else 'structure'))

class Context:
 def __init__(self,rec,S,material,graph,index):
  self.rec=rec;self.material=material;self.graph=graph;self.index=index
  if material=='NiBr2':self.g=p.energy.geometry(graph,index)
  else:
   self.keys=rec['edge_key'];self.counts=np.where(rec['x']==24,14,19);self.grids=[np.array([i/6,j/6,0]) for i in range(6) for j in range(6)]
   self.ss=[p.step.assemble(self.keys,self.counts,[linalg.block_diag(s,s) for s in S],k,True)[0] for k in self.grids]
 def energy(self,h):
  if self.material=='NiBr2':
   ev,_=p.energy.eigens(h,self.g);return float(ev[:,108:288].sum(1).mean())
  return float(self.energy_windows(h)[0])
 def energy_windows(self,h):
  ev=np.array([linalg.eigvalsh(p.step.assemble(self.keys,self.counts,h,k,True)[0],s,subset_by_index=[0,280],driver='gvx',check_finite=False)[:280] for k,s in zip(self.grids,self.ss)])
  deep=float(ev[:,:112].sum(axis=1).mean());valence=float(ev[:,112:280].sum(axis=1).mean())
  return np.array([deep+valence,deep,valence])

def labels_chunk(m,chunk):
 return infer(m,'labels',chunk)

def cr_means(m):
 """Oracle means use validation only, never accessed by the learning function."""
 arrays=[];ids=rows(m,'validation')
 for sid in ids:
  with np.load(dest(m)/'labels'/f'{sid}.npz') as a:arrays.append(a['y'])
 y=np.stack(arrays);geo=np.array([s.split('_')[0] for s in ids]);means=np.zeros_like(y)
 for g in np.unique(geo):means[geo==g]=y[geo==g].mean(axis=0)
 np.savez_compressed(dest(m)/'oracle-means.npz',ids=np.array(ids),mean=means,y=y,geometry=geo)
 # Prediction means are input-only and removed using validation geometry groups.
 if (dest(m)/'learning/models.joblib').exists():
  predicted=[]
  for sid in ids:
   with np.load(dest(m)/'labels'/f'{sid}.npz') as a:predicted.append(learn.apply(dest(m)/'learning/models.joblib',a['X'],a['categories']))
  predicted=np.array(predicted)
  for g in np.unique(geo):predicted[geo==g]-=predicted[geo==g].mean(axis=0)
  np.savez_compressed(dest(m)/'predicted-within.npz',ids=np.array(ids),predicted=predicted)
 variance={}
 with np.load(dest(m)/'labels'/f'{ids[0]}.npz') as a:cats=a['categories']
 for cat in np.unique(cats):
  mask=cats==cat;total=float(np.var(y[:,mask]));b=float(np.var(means[:,mask]));w=float(np.var((y-means)[:,mask]));variance[str(cat)]=dict(total=total,between=b,within=w,between_fraction=b/total,within_fraction=w/total)
 save(dest(m)/'validation-variance.json',variance)

def b_categories(rec,h):
 """Exact orbital masks and spin split from the old decomposition code."""
 # Load old workflow once, isolate its historical modules from v1 imports.
 global workflow
 if 'workflow' not in globals():
  old=R/'experiments/cri3-j-error-decomposition-20261016-v1/control';sys.path.insert(0,str(old))
  workflow=p.module('old_workflow_v2',old/'workflow.py')
 counts=np.where(rec['x']==24,14,19)
 masks=[workflow.categories(k,rec['x'],counts) for k in rec['edge_key']]
 names=sorted({name+'__'+spin for ca in masks for name in ca for spin in ['scalar','spin']})
 return masks,names

def decompose(ctx,base,dft):
 """First order around oracle H; residual replacements in all old categories."""
 masks,names=b_categories(ctx.rec,base);delta=[d-b for d,b in zip(dft,base)];parts={name:[] for name in names}
 for b,ca in zip(delta,masks):
  scalar,spin=workflow.spinparts(b)
  for name in names:
   kind,sn=name.split('__');parts[name].append((scalar if sn=='scalar' else spin)*ca.get(kind,np.zeros_like(b,dtype=bool)))
 assert max(float(abs(sum(parts[n][e] for n in names)-b).max()) for e,b in enumerate(delta))<1e-10
 first=np.zeros((3,len(names)));energy=np.zeros(3);orth=0.
 for k,s in zip(ctx.grids,ctx.ss):
  hb=p.step.assemble(ctx.keys,ctx.counts,base,k,True)[0];ev,c=linalg.eigh(hb,s,subset_by_index=[0,280],driver='gvx',check_finite=False);c=c[:,:280]
  energy+=np.array([ev[:280].sum(),ev[:112].sum(),ev[112:280].sum()])/36
  orth=max(orth,float(abs(c.conj().T@s@c-np.eye(280)).max()))
  densities=[c@c.conj().T,c[:,:112]@c[:,:112].conj().T,c[:,112:]@c[:,112:].conj().T]
  for j,name in enumerate(names):
   dh=p.step.assemble(ctx.keys,ctx.counts,parts[name],k,True)[0]
   first[:,j]+=[float(np.einsum('ij,ji->',density,dh).real)/36 for density in densities]
 assert orth<1e-8
 direct=np.array([ctx.energy_windows([b+c for b,c in zip(base,parts[name])]) for name in names]).T
 assert np.max(abs(first[0]-first[1]-first[2]))<1e-8
 return names,first,direct,energy,orth

def infer(m,mode,chunk,pilot=False):
 """Owned node-local inference, compact statistics, per-model audit H."""
 ids=load(C/'pilot-cri3-structures.json') if pilot and m['material']=='CrI3' else rows(m,'validation')[chunk:chunk+1];assert ids
 root=dest(m)/(('pilot-rank' if pilot and m['material']=='CrI3' else 'pilot' if pilot else mode)+'-tasks')/f'{chunk:06d}'
 protect=p.Protection(root/'protection');protect.add(p.GRAPHS[m['material']],m['split']);protect.add(*[q for q in Path(m['source_model']).rglob('*') if q.is_file()])
 audit=ids[0] if pilot and m['material']=='CrI3' else rows(m,'validation')[0]
 # Preserve the pilot audit only for the two pilot models; all other models at labels stage.
 audit_here=chunk==0 and (pilot or m['id'] not in [MS[0]['id'],MS[6]['id']] and (mode in ('labels','decomposition') or mode=='evaluate' and m['material']=='NiBr2'))
 p.slim.POLICY.update(mode='audit' if audit_here else 'stats-only',models=[m['id']] if audit_here else [],structures=[audit] if audit_here else [])
 with p.LocalTask(m['id']+'-'+mode+str(chunk),root/'run',peak_bytes=1*2**30,model_id=m['id']) as t:
  mon=p.Monitor(t.scratch);passed=False
  try:
   graph=t.scratch/'graphs'/('diagnosis.infer-'+('HSwithM' if m['material']=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();p.graph_subset(p.GRAPHS[m['material']],ids,graph)
   runtime=t.model(m['source_model'],m['epoch'],m['kind']);config=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if m['material']=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');protect.add(config)
   cfg=tomllib.loads(config.read_text());cfg['model'].update(model_dir=str(runtime),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   predictions=t.infer(cfg,graph);assert set(predictions)==set(ids)
   energies=[];references=[];design=[];geometry=[];variants=None
   if mode=='evaluate' and m['material']=='CrI3':
    protect.add(dest(m)/'oracle-means.npz',dest(m)/'predicted-within.npz')
    with np.load(dest(m)/'oracle-means.npz') as a:means={str(s):v for s,v in zip(a['ids'],a['mean'])}
    with np.load(dest(m)/'predicted-within.npz') as a:predicted={str(s):v for s,v in zip(a['ids'],a['predicted'])}
   if mode=='evaluate':protect.add(dest(m)/'learning/models.joblib',V/'models'/m['id']/'learning/models.joblib')
   with zipfile.ZipFile(graph) as z:
    for i,sid in enumerate(ids):
     rec=p.record(z,i);assert rec['magmom'].dtype==np.float64
     with h5py.File(predictions[sid]) as h:assert h['entries'].dtype==np.complex128
     counts,S=p.sb_for(rec,m['material'],protect);sites=p.onsite(rec,S);pred=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
     X,_=learn.features(rec,pred,sites);cats=np.array([s['category'] for s in sites]);atoms=[s['atom'] for s in sites];y=p.labels(pred,dft,sites)
     if mode in ('labels','decomposition'):
      output=dest(m)/'labels'/f'{sid}.npz';output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,X=X,y=y,categories=cats,atoms=np.array(atoms),structure=np.array(sid))
     if mode!='labels':
      ctx=Context(rec,S,m['material'],graph,i);oracle=p.scalar_add(pred,sites,y)
      blocks=[dft,pred,oracle];variants=['DFT','uncorrected','oracle']
      if mode=='evaluate':
       if m['material']=='CrI3':
        blocks.extend([p.scalar_add(pred,sites,means[sid]),p.scalar_add(pred,sites,y-means[sid]),p.scalar_add(pred,sites,predicted[sid])]);variants+=['geometry_only','within_only','full']
       else:
        newX=np.c_[X,extra(rec,atoms)];basefile=V/'models'/m['id']/'learning/models.joblib'
        for variant in ['full','without_anisotropy','without_dm','without_chirality','without_direction']:
         correction=learn.apply(basefile,X,cats,'full');mask=cats=='Ni_d';correction[mask]=learn.apply(dest(m)/'learning/models.joblib',newX[mask],cats[mask],variant)
         blocks.append(p.scalar_add(pred,sites,correction));variants.append(variant)
      b_result=None
      if mode=='evaluate' and m['material']=='CrI3':
       bsource=dest(m)/'decomposition'/f'{sid}.npz';protect.add(bsource)
       with np.load(bsource) as a:b_result={k:a[k].copy() for k in a.files if k.startswith('b_')}
       window_energies=np.c_[b_result['b_window_energies'],np.array([ctx.energy_windows(b) for b in blocks[3:]]).T]
      else:window_energies=np.array([ctx.energy_windows(b) for b in blocks]).T if m['material']=='CrI3' else None
      ee=window_energies[0] if window_energies is not None else np.array([ctx.energy(b) for b in blocks]);mae,gap=np.array([p.metrics(b,dft,sites) for b in blocks]).T
      source=V/'models'/m['id']/'validation'/f'{sid}.npz';protect.add(source)
      with np.load(source) as a:ref=a['energies'][[0,1,6]];x=a['x'];g=str(a['geometry'].item())
      assert abs(ee[:3]-ref).max()<=1e-8,('v1 energy reproduction',sid,ee[:3]-ref)
      energies.append(ee[:3]);references.append(ref);design.append(x);geometry.append(g)
      output=dest(m)/('pilot' if pilot else 'decomposition' if mode=='decomposition' else 'validation')/f'{sid}.npz';output.parent.mkdir(parents=True,exist_ok=True)
      extra_stats={}
      if m['material']=='CrI3' and mode=='decomposition':
       names,linear,direct,oe,orth=decompose(ctx,oracle,dft);assert abs(oe[0]-ee[2])<1e-8
       extra_stats=dict(b_names=np.array(names),b_linear=linear[0],b_direct=direct[0],b_orthogonality=np.array(orth),b_windows=np.array(['all_occupied','deep_1_112','valence_113_280']),b_window_energies=window_energies,b_window_linear=linear,b_window_direct=direct)
       assert np.max(abs(window_energies[0]-window_energies[1]-window_energies[2]))<1e-8
      elif b_result is not None:
       extra_stats=dict(b_result);extra_stats['b_window_energies']=window_energies
      np.savez_compressed(output,structure=np.array(sid),material=np.array(m['material']),energies=ee,mae=mae,onsite_gap=gap,x=x,geometry=np.array(g),variants=np.array(variants),**extra_stats)
     p.slim.validate_statistics(output);print('DONE',m['id'],mode,sid,flush=True);p.budget()
   if pilot:
    new=oldfinal.coefficients(np.array(design).reshape(len(ids),-1),np.array(energies),np.array(geometry),m['material']);ref=oldfinal.coefficients(np.array(design).reshape(len(ids),-1),np.array(references),np.array(geometry),m['material']);difference=float(abs(new-ref).max());assert difference<=1e-8
    save(root/'comparison.json',dict(passed=True,model=m['id'],structures=ids,new_J=new.tolist(),reference_J=ref.tolist(),max_J_difference=difference,max_energy_difference=float(abs(np.array(energies)-references).max()),tolerance=1e-8,variants=variants))
   save(t.dest/'completion.json',dict(done=True,structures=ids,mode=mode,statistics=[str(dest(m)/('labels' if mode=='labels' else 'pilot' if pilot else 'decomposition' if mode=='decomposition' else 'validation')/f'{sid}.npz') for sid in ids]))
   t.hashes.update(protect.hashes);t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind=mode) for s in ids])
   if audit_here:t.audit(audit)
   t.finish();protect.finish();passed=True
  finally:mon.close(root/'resources.json',passed)

if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID'),'Numerical stages require CPU Slurm'
 command=sys.argv[1];m=MS[int(sys.argv[2])]
 if command=='pilot':infer(m,'baseline',0,True)
 elif command=='learning':learning(m)
 elif command=='decomposition':infer(m,'decomposition',int(os.environ.get('SLURM_ARRAY_TASK_ID','0')))
 elif command=='labels':labels_chunk(m,int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[3] if len(sys.argv)>3 else '0')))
 elif command=='means':cr_means(m)
 elif command=='evaluate':infer(m,'evaluate',int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[3] if len(sys.argv)>3 else '0')))
 else:raise ValueError(command)
