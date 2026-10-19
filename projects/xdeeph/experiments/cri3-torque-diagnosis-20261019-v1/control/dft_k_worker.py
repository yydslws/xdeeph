"""DFT-only k-summation; imports original response via immutable full worker."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,time,json,zipfile
from pathlib import Path
from full_worker import E,C,R,OLD,FROZEN,p,np,original,torque,current,atom_metadata,save,budget,BMODELS
sid=sys.argv[1];m=next(v for v in BMODELS if v['id']=='CrI3-G160-long-seed42');root=E/'k-only'/sid;root.mkdir(parents=True,exist_ok=True)
assert sid in ['57_3','44_3'];assert os.environ.get('SLURM_JOB_ID')
prot=p.Protection(root/'protection');prot.add(Path(__file__),C/'full_worker.py',C/'predeclared.md',C/'scope-reduction-20261019.md',OLD/'control/response.py',OLD/'control/run.py',original.GRAPHS['CrI3'],R/'HANDOFF.md')
meta=atom_metadata(m,sid,prot);assert meta['outside_count']==0
save(root/'clipped-moments.json',dict(noop=True,changed=0,bounds_muB=meta['train_bounds_muB'],magnitudes_muB=meta['magnitudes_muB'],inference=False,reason='DFT-only; Cr input directions and magnitudes unchanged'))
with p.LocalTask('torque-diag-k-only-'+sid,root/'run',peak_bytes=512*2**20,model_id='DFT-only') as task:
 mon=p.Monitor(task.scratch);passed=False
 try:
  graph=task.scratch/'graphs'/'diagnosis.HwithM.memory.npz';graph.parent.mkdir();p.graph_subset(original.GRAPHS['CrI3'],[sid],graph)
  with zipfile.ZipFile(graph) as z:rec=p.record(z,0)
  counts,S=p.sb_for(rec,'CrI3',prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
  ref=current(m,sid,'DFT',prot);assert ref['k']==12;save(root/'DFT-k12.json',ref)
  for nk in [16,24]:
   start=time.time();v=torque(rec,counts,S,dft,280,nk,int(os.environ['SLURM_CPUS_PER_TASK']));v['elapsed_seconds']=time.time()-start;save(root/('DFT-k'+str(nk)+'.json'),v);print(sid,'DFT-only k',nk,'DONE',v['elapsed_seconds'],flush=True)
  save(task.dest/'statistics.json',dict(structure=sid,DFT_only=True,outputs=[str(root/('DFT-k'+str(k)+'.json')) for k in [12,16,24]]));task.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='DFT-only-k-summation')]);task.hashes.update(prot.hashes);task.finish();prot.finish();passed=True
  save(root/'completion.json',dict(done=True,DFT_only=True,DFT_run=False,inference=False,raw_deleted=True,job_id=os.environ['SLURM_JOB_ID']))
 finally:mon.close(root/'resources.json',passed)
