"""Diagnosis wrapper; every torque is computed by unchanged original response.at_k."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,json,csv,time,zipfile,tomllib,hashlib,shutil,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];OLD=R/'experiments/tangential-response-matrix-20261018-v1';FROZEN=R/'experiments/frozen-vs-full-response-20261018-v1'
sys.path.insert(0,str(OLD/'control'))
import run as original
p=original.p;np=original.response.np;response=original.response
p.E=E;p.C=C;p.slim.BASE=E;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
p.budget=lambda:budget()
MS=json.loads((OLD/'control/models.json').read_text());SEL=json.loads((OLD/'control/selection.json').read_text())
BMODELS=[m for m in MS if m['material']=='CrI3' or m['id']=='NiBr2-G96-long']
CAT=['M_onsite_spin0','M_onsite_spin1','L_onsite_spin0','L_onsite_spin1','M-L','L-L','M-M']
def save(path,v):p.save(path,v)
def budget():
 s=sum(q.stat().st_size for q in E.rglob('*') if q.is_file());assert s<5*2**30,s;return s

def current(m,s,n,prot):
 for phase in ['pilot','full']:
  root=OLD/phase/m['id']/s
  if (root/'completion.json').exists():
   f=root/n/('result-final.json' if phase=='pilot' else 'result.json');prot.add(f);return json.loads(f.read_text())
 raise FileNotFoundError((m['id'],s,n))

def torque(rec,counts,S,H,nelec,nk,workers):
 # Execute the ORIGINAL per-k implementation, retaining its selected h only.
 # It still computes K/FD energy evaluations internally; no alternative torque formula.
 response.STATE=(rec,counts,S,H,nelec,nk,[.005],False)
 ks=[np.array([a/nk,b/nk,0]) for a in range(nk) for b in range(nk)]
 with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(response.at_k,ks))
 fd=np.mean([v['levels'][0]['gradient_fd'] for v in rows],axis=0)*1000
 return dict(k=nk,selected_h=.005,torque_meV=(-fd).reshape(-1,2).tolist(),atoms=rows[0]['atoms'],gap_eV=min(v['lu'] for v in rows)-max(v['ho'] for v in rows))

def parts(rec,H):
 out={c:[np.zeros_like(h) for h in H] for c in CAT}
 for i,(key,h) in enumerate(zip(rec['edge_key'],H)):
  a,b=map(int,key[3:]);ma=rec['x'][a] in [24,28];mb=rec['x'][b] in [24,28]
  if not np.any(key[:3]) and a==b:
   n=len(h)//2;v=(h[:n,:n]+h[n:,n:])/2;scalar=original.response.block_diag(v,v);prefix='M' if ma else 'L'
   out[prefix+'_onsite_spin0'][i]=scalar;out[prefix+'_onsite_spin1'][i]=h-scalar
  else:out['M-M' if ma and mb else 'L-L' if not ma and not mb else 'M-L'][i]=h
 assert max(float(np.max(abs(sum(out[c][i] for c in CAT)-h))) for i,h in enumerate(H))<1e-12
 return out

def atom_metadata(m,sid,prot):
 source=R/'results/summaries/magnetic-pairs-decomposition-20261009-v1/atom-directions-vs-group-reference.csv';prot.add(source,m['split'])
 rows=[r for r in csv.DictReader(source.open()) if r['material']==m['material']];by={}
 for r in rows:by.setdefault(r['structure_id'],[]).append(r)
 for v in by.values():v.sort(key=lambda x:int(x['atom_index_0based']))
 split=json.loads(Path(m['split']).read_text());train=list(map(str,split['train']));el='24' if m['material']=='CrI3' else '28'
 mags=[float(r['magnitude']) for s in train for r in by[s] if r['atomic_number']==el];lo,hi=min(mags),max(mags)
 r=[r for r in by[sid] if r['atomic_number']==el];magnitude=np.array([float(v['magnitude']) for v in r])
 def unit(rr):
  t=np.deg2rad([float(v['theta_deg']) for v in rr]);f=np.deg2rad([float(v['phi_deg']) for v in rr]);return np.array([np.sin(t)*np.cos(f),np.sin(t)*np.sin(f),np.cos(t)]).T
 u=unit(r);tu=np.array([unit([v for v in by[s] if v['atomic_number']==el]) for s in train]);rms=np.sqrt(np.mean(np.rad2deg(np.arccos(np.clip(np.einsum('ak,jak->ja',u,tu),-1,1)))**2,axis=1))
 pairs=np.rad2deg(np.arccos(np.clip(u@u.T,-1,1)))[np.triu_indices(len(u),1)];mean=u.mean(0);mean/=np.linalg.norm(mean);dev=np.rad2deg(np.arccos(np.clip(u@mean,-1,1)))
 return dict(magnitudes_muB=magnitude.tolist(),train_bounds_muB=[lo,hi],outside_count=int(np.sum((magnitude<lo)|(magnitude>hi))),nearest_training_structure=train[int(rms.argmin())],nearest_training_RMS_deg=float(rms.min()),internal_pair_angle_deg=pairs.tolist(),deviation_mean_direction_deg=dev.tolist())

def worker(mi,si,phase):
 assert os.environ.get('SLURM_JOB_ID'),'CPU Slurm required'
 m=BMODELS[mi];mat=m['material'];sid=SEL[mat]['selected'][si]['id'];root=E/'tasks'/m['id']/sid;root.mkdir(parents=True,exist_ok=True)
 prot=p.Protection(root/'protection');prot.add(Path(__file__),C/'predeclared.md',C/'Ni-input-clarification.md',OLD/'control/response.py',OLD/'control/run.py',FROZEN/'control/response_core.py',FROZEN/'control/supplementary_followup_v3.py',original.GRAPHS[mat],Path(m['split']),R/'HANDOFF.md');prot.add(*[q for q in Path(m['source_model']).rglob('*') if q.is_file()])
 meta=atom_metadata(m,sid,prot);save(root/'magnetic.json',meta)
 with p.LocalTask('torque-diag-'+m['id']+'-'+sid,root/'run',peak_bytes=1024*2**20,model_id=m['id']) as task:
  mon=p.Monitor(task.scratch);passed=False
  try:
   graph=task.scratch/'graphs'/('diagnosis.infer-'+('HSwithM' if mat=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();p.graph_subset(original.GRAPHS[mat],[sid],graph)
   with zipfile.ZipFile(graph) as z:rec=p.record(z,0)
   # Prompt 15: training-element range clipping before inference, no direction change.
   lo,hi=meta['train_bounds_muB'];ix=rec['x']==(24 if mat=='CrI3' else 28);before=rec['magmom'][ix,1].copy();after=np.clip(before,lo,hi) if mat=='CrI3' else before.copy()
   assert np.max(abs(before-np.array(meta['magnitudes_muB'])))<1e-12
   save(root/'clipping.json',dict(rule='Cr training-element min/max only; Ni control retains original input',outside_training_range=int(np.sum((before<lo)|(before>hi))),bounds_muB=[lo,hi],before=before.tolist(),after=after.tolist(),changed=int(np.sum(before!=after)),noop=bool(np.array_equal(before,after))))
   assert np.array_equal(before,after),'Unexpected out-of-range reference: stop rather than mix clipped and original torque tables'
   model=task.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if mat=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');prot.add(base);cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   predictions=task.infer(cfg,graph);counts,S=p.sb_for(rec,mat,prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);pred=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);assert all(h.dtype==np.complex128 for h in pred+dft)
   nelec=280 if mat=='CrI3' else 288;workers=int(os.environ['SLURM_CPUS_PER_TASK']);refd=current(m,sid,'DFT',prot);refm=current(m,sid,'model',prot);nk=refd['k'];assert refm['k']==nk
   baselines={}
   for name,H,ref in [('DFT',dft,refd),('model',pred,refm)]:
    start=time.time();v=torque(rec,counts,S,H,nelec,nk,workers);v['elapsed_seconds']=time.time()-start;diff=float(np.max(abs(np.array(v['torque_meV'])-np.array(ref['torque_meV']))));v['original_max_difference_meV']=diff;save(root/(name+'.json'),v);assert diff<1e-10,(name,diff);baselines[name]=v;print(m['id'],sid,name,'reproduced',diff,flush=True)
   if phase=='pilot':
    prot.add(OLD/'torques.csv');rows=[r for r in csv.DictReader((OLD/'torques.csv').open()) if r['model']==m['id'] and r['structure']==sid];diffs={}
    for name in ['DFT','model']:
     a=np.array([[float(r[name+'_a']),float(r[name+'_b'])] for r in rows]);b=np.array(baselines[name]['torque_meV']);diffs[name]=float(np.max(abs(a-b)));assert diffs[name]<1e-10
    save(C/'pilot-gate.json',dict(passed=True,model=m['id'],structure=sid,max_difference_meV=diffs,method='unchanged response.at_k; selected h=.005; original final k',elapsed_seconds=time.time()-mon.start))
   blockstats={};err=parts(rec,[a-b for a,b in zip(pred,dft)]);zero=np.zeros_like(np.array(baselines['DFT']['torque_meV']))
   for c in CAT:
    vals=[]
    for key,h in zip(rec['edge_key'],err[c]):
     # For hopping spin categories every element is part of the selected block.
     a,b=map(int,key[3:]);ons=not np.any(key[:3]) and a==b;ma=rec['x'][a] in [24,28];mb=rec['x'][b] in [24,28]
     match=(c.startswith('M_onsite') and ons and ma) or (c.startswith('L_onsite') and ons and not ma) or (not ons and c==('M-M' if ma and mb else 'L-L' if not ma and not mb else 'M-L'))
     if match:vals.extend(abs(h).ravel())
    blockstats[c]=dict(H_component_MAE_meV=float(np.mean(vals))*1000)
    for mode,H in [('replace',[h-e for h,e in zip(pred,err[c])]),('only',[h+e for h,e in zip(dft,err[c])])]:
     start=time.time();v=torque(rec,counts,S,H,nelec,nk,workers);v['elapsed_seconds']=time.time()-start;save(root/(c+'-'+mode+'.json'),v);print(m['id'],sid,c,mode,'DONE',v['elapsed_seconds'],flush=True)
   mae={}
   for name,mask in [('all',[True]*len(pred)),('M_onsite',[not np.any(k[:3]) and k[3]==k[4] and rec['x'][k[3]] in [24,28] for k in rec['edge_key']]),('L_onsite',[not np.any(k[:3]) and k[3]==k[4] and rec['x'][k[3]] not in [24,28] for k in rec['edge_key']])]:mae[name]=float(np.mean(np.concatenate([abs(a-b).ravel() for a,b,yes in zip(pred,dft,mask) if yes])))*1000
   save(root/'H-errors.json',dict(MAE_meV=mae,components=blockstats))
   if mat=='CrI3' and m['id']=='CrI3-G160-long-seed42':
    # Original pilot checked 8->12. Reuse production 12, check16 and add24.
    for fine in [16,24]:
     start=time.time();v=torque(rec,counts,S,dft,nelec,fine,workers);v['elapsed_seconds']=time.time()-start;save(root/('DFT-k'+str(fine)+'.json'),v);print(sid,'DFT k',fine,'DONE',flush=True)
   save(task.dest/'statistics.json',dict(model=m['id'],structure=sid,outputs=[str(q) for q in root.glob('*.json')],block_categories=CAT));task.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='torque-diagnosis')]);task.hashes.update(prot.hashes);task.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,model=m['id'],structure=sid,raw_deleted=True,job_id=os.environ['SLURM_JOB_ID']))
  finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':worker(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
