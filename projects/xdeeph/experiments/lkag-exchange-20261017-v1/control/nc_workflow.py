import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,time,zipfile,tomllib,shutil,traceback
from pathlib import Path
import numpy as np
from prepare import R,E,C,GRAPHS,save,sha
from noncollinear import Response,close
V=R/'experiments/onsite-shift-correction-20261017-v1/control'
sys.path[:0]=[str(V),str(V/'deps')]
# Force old pipeline's explicit imports to resolve against its own directory.
import pipeline as p
from threadpoolctl import threadpool_limits
p.E=E;p.C=C;p.slim.BASE=E;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
MS=json.loads((C/'models.json').read_text());SELECTION=json.loads((C/'selection.json').read_text())
KLIST=[4,6,8,12,16,24,32];ZLIST=[32,64,128,256,512]

def summary(r):return {k:r[k] for k in ['k','contour','J_meV','J13_meV','gap_eV','residual_mean','torque_rms_meV','diagonalize_seconds','integrate_seconds']}
def solve(rec,counts,S,H,material,out,fixed=None):
 history=[];nelec=288 if material=='NiBr2' else 280
 def store(r,kind,check=None):
  history.append(dict(**summary(r),kind=kind,check=check));save(out/'convergence.json',history);print('LKAG',out.name,summary(r),kind,check,flush=True)
 if fixed is None:
  nk=4;sp=Response(rec,counts,S,H,nelec,nk);previous=None;streak=0
  # Topological shell check: correct periodic-image enumeration is essential.
  sh=np.array([b['shell'] for b in sp.bonds]);expected=[54,54,54] if material=='NiBr2' else [24,48,24];assert [int(sum(sh==s)) for s in [1,2,3]]==expected,('bad shells',[(s,int(sum(sh==s))) for s in [1,2,3]])
  for nz in ZLIST:
   r=sp.integrate(nz);check=close(previous,r) if previous else None;store(r,'contour',check);streak=streak+1 if check and check['passed'] else 0;previous=r
   if streak>=2:break
  else:raise RuntimeError('Contour upper limit failed')
  previous=r;streak=0
  for nk in KLIST[1:]:
   del sp;sp=Response(rec,counts,S,H,nelec,nk);r=sp.integrate(nz);check=close(previous,r);store(r,'k',check);streak=streak+1 if check['passed'] else 0;previous=r
   if streak>=2:break
  else:raise RuntimeError('k upper limit failed')
  while nz<512:
   fine=sp.integrate(nz*2);check=close(r,fine);store(fine,'final_contour',check);nz*=2;r=fine
   if check['passed']:break
  else:raise RuntimeError('Final contour upper limit failed')
 else:
  nk,nz=fixed
  # Production verifies the pilot-derived common setting against a finer grid
  # and contour independently; convergence failure triggers full adaptive run.
  if nk==32 or nz==512:return solve(rec,counts,S,H,material,out,None)
  sp=Response(rec,counts,S,H,nelec,nk);r=sp.integrate(nz);store(r,'production_base');fine=sp.integrate(nz*2);zc=close(r,fine);store(fine,'production_contour',zc);del sp
  nnext=KLIST[KLIST.index(nk)+1];sp=Response(rec,counts,S,H,nelec,nnext);kf=sp.integrate(nz*2);kc=close(fine,kf);store(kf,'production_k',kc)
  if not (zc['passed'] and kc['passed']):
   save(out/'production-failed-checks.json',dict(contour=zc,k=kc));return solve(rec,counts,S,H,material,out,None)
  r=kf
 save(out/'result.json',dict(**r,converged=True,definition='frozen onsite odd longitudinal exchange-field, transverse Hessian isotropic projection',soc_in_full_G=True));return r

def run(modelindex,structureindex,phase):
 assert os.environ.get('SLURM_JOB_ID'),'CPU Slurm required';assert json.loads((E/'noncollinear-method-checks.json').read_text())['passed']
 m=MS[modelindex];material=m['material'];s=SELECTION[material]['selected'][structureindex];sid=s['id'];root=E/'noncollinear'/phase/m['id']/sid;root.mkdir(parents=True,exist_ok=True);prot=p.Protection(root/'protection');prot.add(GRAPHS[material],Path(m['split']),C/'predeclared.md',C/'noncollinear.py',C/'nc_workflow.py');prot.add(*[q for q in Path(m['source_model']).rglob('*') if q.is_file()])
 if phase=='full':
  pilot=json.loads((E/'noncollinear/pilot-settings.json').read_text());assert pilot['passed'];fixed=tuple(pilot['settings'][material])
 else:fixed=None
 with p.LocalTask('lkag-nc-'+phase+'-'+m['id']+'-'+sid,root/'run',peak_bytes=4*2**30,model_id=m['id']) as t:
  mon=p.Monitor(t.scratch);passed=False
  try:
   graph=t.scratch/'graphs'/('lkagnc.infer-'+('HSwithM' if material=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();p.graph_subset(GRAPHS[material],[sid],graph);model=t.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if material=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');prot.add(base);cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   predictions=t.infer(cfg,graph);assert set(predictions)=={sid};print('INFERENCE_DONE',m['id'],sid,flush=True)
   with zipfile.ZipFile(graph) as z:rec=p.record(z,0)
   counts,S=p.sb_for(rec,material,prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);pred=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);assert all(b.dtype==np.complex128 for b in pred);sites=p.onsite(rec,S);shifts=p.labels(pred,dft,sites);oracle=p.scalar_add(pred,sites,shifts);results={}
   save(root/'oracle-shifts.json',dict(categories=[x['category'] for x in sites],atoms=[x['atom'] for x in sites],shifts_eV=shifts.tolist()))
   with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):
    for name,H in [('DFT',dft),('model',pred),('oracle',oracle)]:results[name]=solve(rec,counts,S,H,material,root/name,fixed)
   save(t.dest/'statistics.json',dict(material=material,model=m['id'],structure=sid,J_meV={n:r['J_meV'] for n,r in results.items()},results=[str(root/n/'result.json') for n in results]));t.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='noncollinear-reference')]);t.hashes.update(prot.hashes)
   save(root/'raw-deletion-plan.json',dict(raw=t.receipt['raw'],statistics=str(t.dest/'statistics.json'),policy='only this newly generated node-local scratch; old scientific data untouched'))
   t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,model=m['id'],structure=sid,phase=phase,raw_deleted=True,job_id=os.environ['SLURM_JOB_ID']))
  finally:mon.close(root/'resources.json',passed)

if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
