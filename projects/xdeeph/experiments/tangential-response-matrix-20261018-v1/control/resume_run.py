import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,json,time,zipfile,tomllib,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];OLD=R/'experiments/lkag-exchange-20261017-v1'
sys.path.insert(1,str(OLD/'control'))
import nc_workflow as old
from nc_shells import Response
from prepare import save,sha,GRAPHS
import response
p=old.p;p.E=E;p.C=C;p.slim.BASE=E;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
p.budget=lambda:sum(f.stat().st_size for f in E.rglob('*') if f.is_file())
MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text())
def oldpath(m,sid,name):
 for phase in ['full','pilot']:
  q=OLD/'noncollinear'/phase/m['id']/sid/name/'result.json'
  if q.exists():return q
 raise FileNotFoundError((m,sid,name))
def run(mi,si,phase):
 assert os.environ.get('SLURM_JOB_ID');m=MS[mi];mat=m['material'];sid=SEL[mat]['selected'][si]['id'];root=E/phase/m['id']/sid
 root.mkdir(parents=True,exist_ok=True);prot=p.Protection(root/'protection');prot.add(GRAPHS[mat],Path(m['split']),C/'predeclared.md',C/'response.py',C/'run.py');prot.add(*[q for q in Path(m['source_model']).rglob('*') if q.is_file()]);assert p.budget()<10*2**30
 with p.LocalTask('tangent-'+phase+'-'+m['id']+'-'+sid,root/'run-recovery',peak_bytes=512*2**20,model_id=m['id']) as t:
  mon=p.Monitor(t.scratch);passed=False
  try:
   graph=t.scratch/'graphs'/('tangent.infer-'+('HSwithM' if mat=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();p.graph_subset(GRAPHS[mat],[sid],graph);model=t.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if mat=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');prot.add(base);cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
   predictions=t.infer(cfg,graph)
   with zipfile.ZipFile(graph) as z:rec=p.record(z,0)
   counts,S=p.sb_for(rec,mat,prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);pred=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);nelec=288 if mat=='NiBr2' else 280
   for name,H in [('DFT',dft),('model',pred)]:
    existing=root/name/('result-final.json' if phase=='pilot' else 'result.json')
    if existing.exists():
     assert json.loads(existing.read_text())['passed']
     print('RECOVERY reuse',existing,flush=True)
     continue
    assert all(h.dtype==response.np.complex128 for h in H)
    prior=oldpath(m,sid,name);prot.add(prior);ref=json.loads(prior.read_text())
    if phase=='reproduction':
     start=time.time();sp=Response(rec,counts,S,H,nelec,ref['k']);v=sp.integrate(ref['contour']);a=response.np.array(v['J_meV']);b=response.np.array(ref['J_meV']);err=float(response.np.max(abs(a-b)/response.np.maximum(abs(b),1e-12)));v.update(relative_reproduction_error=err,passed=err<=1e-8,source=str(prior),elapsed_seconds=time.time()-start);save(root/name/'result.json',v);assert v['passed'],(name,err);del sp
    else:
     nk=max(ref['k'],json.loads((C/'pilot-gate.json').read_text())['k'][mat] if phase=='full' else ref['k'])
     if phase=='pilot' and (root/name/'result.json').exists():
      v=json.loads((root/name/'result.json').read_text());assert v['passed'] and v['k']==nk
     else:
      start=time.time();v=response.solve(rec,counts,S,H,nelec,nk,8,phase=='pilot');v.update(elapsed_seconds=time.time()-start);save(root/name/'result.json',v);assert v['passed'],(name,'FD checks failed')
     if phase=='pilot':
      fine=[4,6,8,12,16,24,32][[4,6,8,12,16,24,32].index(nk)+1];w=response.solve(rec,counts,S,H,nelec,fine,8,False);ka,kb=response.np.array(v['K_meV']),response.np.array(w['K_meV']);change=float(response.np.linalg.norm(ka-kb)/response.np.linalg.norm(kb));save(root/name/'k-check.json',dict(passed=change<.01 and w['passed'],change=change,result=w));assert change<.01 and w['passed'];v=w;save(root/name/'result-final.json',v)
    print(phase,m['id'],sid,name,'DONE',flush=True)
   save(t.dest/'statistics.json',dict(outputs=[str(root/n/'result.json') for n in ['DFT','model']]));t.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind=phase)]);t.hashes.update(prot.hashes);t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,phase=phase,model=m['id'],structure=sid,job_id=os.environ['SLURM_JOB_ID'],raw_deleted=True))
  finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
