# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
"""Future MAE remeasurement adapter. Preserve batch order, fp32 and metric."""
import os,sys,json,tomllib,zipfile,io,importlib.util
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
B=Path(__file__).resolve().parent;R=Path('/share/lws/projects/xdeeph');sys.path[:0]=[str(B),str(R/'code')]
import numpy as np,h5py
from storage_slim import storage_args,Task,save,write,protect,audit_sid,sha
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy

def run(manifest,job_name):
 manifest=Path(manifest);m=json.loads(manifest.read_text());job=next(j for j in m['jobs'] if j['name']==job_name);model=next(x for x in m['models'] if x['key']==job['model_key']);profile=m['profiles'][job['profile']];old=Path(job['directory']);cfg=tomllib.loads((old/'config.toml').read_text());graph=Path(profile['graph'])
 assert cfg['system']['float_type']=='fp32','This remeasurement protocol is fp32; never silently change it'
 with Task('bs1-'+job_name,B/'new-results'/'bs1-remeasure'/job_name,peak_bytes=20*2**30,model_id=job['model_key']) as t:
  t.hashes.update(protect([R/'HANDOFF.md',manifest,old/'config.toml',graph]))
  cfg['model']['model_dir']=str(t.model(cfg['model']['model_dir'],cfg['model']['load_model_epoch'],cfg['model']['load_model_type'],preserve_train_config=True))
  # Keep the existing ordered sampler and JIT tap without editing encrypted code.
  source=(manifest.parent/'infer.py').read_text();a=source.index('D=Path(sys.argv[1])');b=source.index('import jax',a)
  source=source[:a]+"D=Path(sys.argv[1]);OUT=D\njob=json.loads((D/'job.json').read_text());profile=json.loads((D/'profile.json').read_text())\n"+source[b:]
  # Infer reads the new config's scratch outputs rather than D/outputs.
  source=source.replace("(D/'outputs').glob", "Path(json.loads((D/'output-path.json').read_text())['path']).glob")
  runner=t.scratch/'ordered-infer.py';runner.write_text(source);t.receipt['ordered_inference_source_sha256']=sha(manifest.parent/'infer.py')
  save(t.scratch/'job.json',job);save(t.scratch/'profile.json',profile);save(t.scratch/'output-path.json',dict(path=str(t.scratch/'outputs')))
  def command(cp):return ['/share/lws/environments/deeph-xlafix/bin/python','-B',str(runner),str(t.scratch)]
  pred=t.infer(cfg,graph,preserve_precision=True,runner=command);assert set(pred)=={r['state_id'] for r in profile['records']}
  batches=json.loads((t.scratch/'actual-batches.json').read_text());t.receipt['actual_batches']=batches;actual={}
  assert len(batches)==len(job['expected_batches'])
  for b,expected in zip(batches,job['expected_batches']):
   assert b['global_structure_indices']==expected and b['actual_structure_count']==len(expected)
   for i in expected:actual[i]=b
  rows=[]
  with zipfile.ZipFile(graph) as z:
   mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'))
   for i,r in enumerate(profile['records']):
    sm=npy(z,f'{i}:shape_mask.npy');mask=npy(z,f'{i}:mask.npy');keys=npy(z,f'{i}:edge_key.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(z,f'{i}:x.npy')]);lab=decode_graph_labels(npy(z,f'{i}:label.npy'),sm,keys,counts,common);vm=decode_graph_labels((sm&mask).astype(np.complex128),sm,keys,counts,common);label=np.concatenate([v.ravel() for v in lab]);valid=np.concatenate([v.ravel().real.astype(bool) for v in vm])
    with h5py.File(pred[r['state_id']]) as h:assert h['entries'].dtype==np.complex64
    value=np.concatenate([v.ravel() for v in read_hdf5_blocks(pred[r['state_id']],keys,counts)]);assert np.isfinite(value).all();delta=np.abs((value-label)[valid]);assert len(delta)>0;b=actual[i]
    rows.append(dict(model=model['name'],material=model['material'],train_bs=model['train_bs'],inference_bs=job['bs'],structure_id=r['source_id'],mae=float(np.mean(delta)),valid_elements=len(delta),actual_batch_structures=b['actual_structure_count'],batch_index=b['batch_index'],last_incomplete_batch=b['last_incomplete_batch']))
  aggregate=dict(pooled=float(sum(r['mae']*r['valid_elements'] for r in rows)/sum(r['valid_elements'] for r in rows)),structure_mean=float(np.mean([r['mae'] for r in rows])),structures=len(rows));aggregate['native_forward_structure_mean']=float(np.mean([x['mae'] for b in batches for x in b.get('native_forward_mae',[])]))
  write(t.dest/'per-structure.csv',rows);save(t.dest/'mae-confirmed.json',dict(rows=rows,aggregate=aggregate));save(t.dest/'summary.json',aggregate)
  sids=sorted(set(r['source_id'] for r in profile['records']))
  for sid in sids:t.compact(graph,profile['records'],sid,pred,allow_complex64=True)
  audit,reason=audit_sid(model['material'],sids);t.audit(audit,reason) if audit is not None else None;t.receipt['manifest']=dict(path=str(manifest),sha256=sha(manifest),records=profile['records']);t.receipt['precision_policy']='original fp32/complex64 predictions losslessly promoted to complex128 archive; cannot recover missing fp64 precision';t.finish()
if __name__=='__main__':
 storage_args();run(*sys.argv[1:])

