"""Reuse the forward-check JIT tap, recording real graph IDs (excluding padding)."""
import sys,json,os,time,runpy
from pathlib import Path
import numpy as np
D=Path(sys.argv[1]);OUT=D.parents[1]
job=json.loads((D/'job.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text());profile=manifest['profiles'][job['profile']]
import jax
original_jit=jax.jit
calls=[]
class PredictTap:
 def __init__(self,compiled):self.compiled=compiled
 def __getattr__(self,name):return getattr(self.compiled,name)
 def __call__(self,*args,**kwargs):
  batch=args[2];assert isinstance(batch,dict)
  gb=np.asarray(batch['global_batch']);ids,counts=np.unique(gb[gb>=0],return_counts=True)
  i=len(calls);expected=job['expected_batches'][i] if i<len(job['expected_batches']) else []
  record={'batch_index':i,'actual_structure_count':len(ids),'global_structure_indices':ids.tolist(),'node_counts':counts.tolist(),'structure_ids':[profile['records'][int(k)]['state_id'] for k in ids],'expected_indices':expected,'input_dtypes':{k:str(v.dtype) for k,v in batch.items() if hasattr(v,'dtype')},'last_incomplete_batch':len(expected)<job['bs']}
  calls.append(record);(D/'actual-batches.json').write_text(json.dumps(calls,indent=2))
  assert ids.tolist()==expected,record
  assert counts.tolist()==[profile['node_counts'][k] for k in expected],record
  assert len(ids)==job['bs'] or (i==len(job['expected_batches'])-1 and len(ids)==len(expected)),record
  assert str(batch['edge_attr'].dtype)=='float32',record
  result=self.compiled(*args,**kwargs)
  # Native unsymmetrized forward MAE is diagnostic only, not the requested HDF5 MAE.
  pred=np.asarray(result);lab=np.asarray(batch['label']);mask=np.asarray(batch['mask']);eb=np.asarray(batch['global_edges_batch'])
  if pred.shape==lab.shape:
   record['native_forward_mae']=[{'structure_index':int(k),'mae':float(np.mean(np.abs((pred-lab)[mask & (eb[:,None]==k)]))),'valid_elements':int(np.count_nonzero(mask & (eb[:,None]==k)))} for k in ids]
  (D/'actual-batches.json').write_text(json.dumps(calls,indent=2));return result
def tapped_jit(fn=None,*args,**kwargs):
 if fn is None:return lambda f:tapped_jit(f,*args,**kwargs)
 compiled=original_jit(fn,*args,**kwargs)
 return PredictTap(compiled) if getattr(fn,'__name__','')=='_predict' else compiled
jax.jit=tapped_jit
import deepx.XuSgpnNlJomLoCLIz.XzE5Acj05r8nDeilB.X5ZSKywwCHX13hEsj as pipeline
original_get=pipeline.get_inferencer
def ordered_get(*args,**kwargs):
 obj=original_get(*args,**kwargs)
 sampler=obj.infer_loader.batch_sampler
 sampler.get_indices=lambda:iter([np.asarray(x,dtype=np.int64) for x in job['expected_batches']])
 (D/'sampler-order.json').write_text(json.dumps({'sampler_class':type(sampler).__module__+'.'+type(sampler).__name__,'method':'get_indices override, same existing by_structure sampler','indices':job['expected_batches']},indent=2))
 return obj
pipeline.get_inferencer=ordered_get
sys.argv=['deeph','infer',str(D/'config.toml')]
success=False
try:
 try:
  runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
 except SystemExit as e:
  if e.code not in (None,0):raise
 assert len(calls)==len(job['expected_batches']),(len(calls),len(job['expected_batches']))
 assert len(list((D/'outputs').glob('*/dft/*/hamiltonian_pred.h5')))==len(profile['records'])
 success=True
finally:
 (D/'runtime.json').write_text(json.dumps({'success':success,'actual_batches_valid':success,'jax_enable_x64':bool(jax.config.jax_enable_x64),'jax_version':jax.__version__,'devices':[str(d) for d in jax.devices()],'job_id':os.getenv('SLURM_JOB_ID'),'compilation_cache_dir':str(jax.config.jax_compilation_cache_dir)},indent=2))
