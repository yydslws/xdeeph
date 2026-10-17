"""Resume only our failed Cr pilot scratch without repeating inference."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,shutil,zipfile
from pathlib import Path
import numpy as np
from prepare import E,C,R,save,sha
import nc_workflow as w
from nc_shells import Response
from threadpoolctl import threadpool_limits
w.Response=Response;p=w.p
root=E/'noncollinear/pilot/CrI3-G160-long-seed42/16_9';rp=root/'run/receipt.json';receipt=json.loads(rp.read_text());assert receipt['status']=='failed' and 'bad shells' in receipt['reason'];scratch=Path(receipt['node_local_scratch_preserved']);assert scratch.is_dir();p.slim.verify(receipt['source_hashes']);shutil.copyfile(rp,root/'run/receipt-shell-failure.json')
prot=p.Protection(root/'resume-protection');prot.add(C/'nc_resume_cr.py',C/'nc_shells.py',C/'predeclared-shell-clarification.md',R/'experiments/cri3-exchange-j-20261016-v1/control/shells.json');t=object.__new__(p.slim.Task);t.dest=root/'run';t.scratch=scratch;t.token=(scratch/'.owned-task').read_text();t.receipt=receipt;t.hashes=dict(receipt['source_hashes']);t.policy=dict(mode='stats-only',models=[],structures=[]);t.model_id='CrI3-G160-long-seed42';t.id=receipt['task_id'];reservation=p.Reservation(4*2**30,root/'resume');reservation.start(scratch);mon=p.Monitor(scratch);passed=False
try:
 graph=Path(receipt['graph']['path']);pred=next(scratch.glob('outputs/**/hamiltonian_pred.h5'))
 with zipfile.ZipFile(graph) as z:rec=p.record(z,0)
 counts,S=p.sb_for(rec,'CrI3',prot);dft=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19);model=p.pc.read_hdf5_blocks(pred,rec['edge_key'],counts);sites=p.onsite(rec,S);shifts=p.labels(model,dft,sites);oracle=p.scalar_add(model,sites,shifts);results={}
 save(root/'oracle-shifts.json',dict(categories=[s['category'] for s in sites],atoms=[s['atom'] for s in sites],shifts_eV=shifts.tolist()))
 with threadpool_limits(limits=int(os.environ['SLURM_CPUS_PER_TASK'])):
  for name,H in [('DFT',dft),('model',model),('oracle',oracle)]:results[name]=w.solve(rec,counts,S,H,'CrI3',root/name,None)
 save(t.dest/'statistics.json',dict(material='CrI3',model=t.model_id,structure='16_9',J_meV={n:r['J_meV'] for n,r in results.items()},results=[str(root/n/'result.json') for n in results]));t.receipt['manifest']=dict(records=[dict(state_id='16_9',source_id='16_9',kind='noncollinear-reference')]);t.hashes.update(prot.hashes);save(root/'raw-deletion-plan.json',dict(raw=receipt['raw'],statistics=str(t.dest/'statistics.json'),reused_failed_scratch=True));t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,model=t.model_id,structure='16_9',phase='pilot',raw_deleted=True,job_id=os.environ['SLURM_JOB_ID'],original_job_id='27618',shell_repair=True))
finally:mon.close(root/'resources.json',passed);reservation.close()
