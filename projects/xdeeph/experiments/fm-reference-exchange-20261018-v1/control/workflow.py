import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,json,zipfile,tomllib,time,traceback
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';OLD=R/'experiments/lkag-exchange-20261017-v1';LK=OLD/'control'
sys.path.insert(0,str(LK))
import nc_workflow as w
from nc_shells import Response
w.Response=Response
p=w.p
sys.path.insert(0,str(R/'experiments/frozen-vs-full-response-20261018-v1/control'))
from response_core import graph_write
p.E=E;p.C=C;p.slim.BASE=E;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
from threadpoolctl import threadpool_limits
MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text());ST=json.loads((C/'training-moments.json').read_text())
def save(path,v):p.save(path,v)
def budget():
 n=sum(f.stat().st_size for f in E.rglob('*') if f.is_file());assert n<10*2**30,n;return n
p.budget=budget

def run(mi,si,phase):
 assert os.environ.get('SLURM_JOB_ID')
 m=MS[mi];mat=m['material'];repro=phase=='reproduce';pilot=phase=='pilot';s=w.SELECTION[mat]['selected'][0] if repro else SEL[mat]['selected'][si];sid=s['id'];root=E/'tasks'/phase/m['id']/sid;root.mkdir(parents=True,exist_ok=True);budget()
 prot=p.Protection(root/'protection');prot.add(w.GRAPHS[mat],m['split'],C/'predeclared.md',C/'workflow.py',C/'selection.json',C/'training-moments.json',LK/'noncollinear.py',LK/'lkag.py',LK/'nc_shells.py',LK/'nc_workflow.py');prot.add(*[f for f in Path(m['source_model']).rglob('*') if f.is_file()])
 with zipfile.ZipFile(w.GRAPHS[mat]) as z:rec=p.record(z,s['index'])
 if repro:states=[('original',sid,None)]
 else:
  mag=np.asarray(rec['magmom'],np.float64).copy();mask=rec['x']==(28 if mat=='NiBr2' else 24);mag[mask,1]=np.clip(mag[mask,1],ST[mat]['min'],ST[mat]['max']);states=[('A',sid,mag)]
  if not pilot:
   for tag,theta in [('FMz',0.),('FMx',90.)]:
    fm=mag.copy();fm[mask,1]=ST[mat]['mean'];fm[mask,2]=theta;fm[mask,3]=0.;states.append((tag,sid+'__'+tag,fm))
 fixed=None if (repro or pilot) else tuple(json.loads((E/'pilot-settings.json').read_text())['settings'][mat])
 with p.LocalTask('fm-'+phase+'-'+m['id']+'-'+sid,root/'run',peak_bytes=4*2**30,model_id=m['id']) as t:
  mon=p.Monitor(t.scratch);passed=False
  try:
   graph=t.scratch/'graphs'/('fmref.infer-'+('HSwithM' if mat=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();graph_write(w.GRAPHS[mat],[(s['index'],state,mag) for tag,state,mag in states],graph)
   model=t.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if mat=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');prot.add(base);cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   pred=t.infer(cfg,graph);results={}
   with zipfile.ZipFile(graph) as z,threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):
    for index,(tag,state,mag) in enumerate(states):
     rr=p.record(z,index);rr['structure_id']=np.array(sid) # overlap geometry lookup uses original ID
     counts,S=p.sb_for(rr,mat,prot);H=p.pc.read_hdf5_blocks(pred[state],rr['edge_key'],counts);assert all(b.dtype==np.complex128 for b in H)
     if repro:
      old=OLD/'noncollinear/pilot'/m['id']/sid/'model/result.json';prot.add(old);target=json.loads(old.read_text());sp=Response(rr,counts,S,H,288,target['k']);result=sp.integrate(target['contour']);rel=abs(np.array(result['J_meV'])/target['J_meV']-1);save(root/'model/result.json',result);save(root/'reproduction.json',dict(passed=bool(np.all(rel<1e-8)),relative_error=rel.tolist(),old=str(old),J_old=target['J_meV'],J_new=result['J_meV']));assert np.all(rel<1e-8),rel;del sp
     else:
      results[tag]=w.solve(rr,counts,S,H,mat,root/tag/'model',fixed)
      if tag=='A' and mi in [0,8]:
       dft=p.pc.decode_graph_labels(rr['label'],rr['shape_mask'],rr['edge_key'],counts,19);results['DFT']=w.solve(rr,counts,S,dft,mat,root/tag/'DFT',fixed)
   save(t.dest/'statistics.json',dict(material=mat,model=m['id'],structure=sid,phase=phase,results=list(results),reproduce=repro));t.receipt['manifest']=dict(records=[dict(state_id=state,source_id=sid,kind=tag) for tag,state,mag in states]);t.hashes.update(prot.hashes);save(root/'raw-deletion-plan.json',dict(raw=t.receipt['raw'],statistics=str(t.dest/'statistics.json')));t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,phase=phase,model=m['id'],structure=sid,raw_deleted=True,job_id=os.environ['SLURM_JOB_ID']))
  finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
