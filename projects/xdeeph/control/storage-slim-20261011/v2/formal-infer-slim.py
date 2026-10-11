# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
"""Formal N3 fp64 future CLI entry: CONFIG MANIFEST MODEL_ID.
A manifest is required so no bare inference can silently discard unanalyzed data.
"""
import os,sys,json,tomllib,zipfile
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent;sys.path[:0]=[str(B),str(R/'code')]
from storage_slim import storage_args,Task,write,save,protect,audit_sid,sha
from evaluation.smoothness import score
from evaluation.a3_fp64 import output_index
import numpy as np

def run(config,manifest,model_id):
 cfg=tomllib.loads(Path(config).read_text());m=json.loads(Path(manifest).read_text());assert cfg['system']['float_type']=='fp64';assert cfg['model']['diffusion_iterations']==2
 assert m.get('combined_graph') and m.get('combined_records'),'Merged formal manifest required; do not run without scoring metadata'
 graph=Path(m['combined_graph']);sids=[s['structure_id'] for s in m['structures']]
 with Task('formal-'+model_id,B/'new-results'/'formal'/model_id,model_id=model_id) as t:
  t.hashes.update(protect([R/'HANDOFF.md',config,manifest,graph]));source=cfg['model']['model_dir'];ep=cfg['model']['load_model_epoch'];mode=cfg['model']['load_model_type'];cfg['model']['model_dir']=str(t.model(source,ep,mode))
  pred=t.infer(cfg,graph);assert set(pred)=={r['state_id'] for r in m['combined_records']}
  zeros={r['state_id']:pred[r['state_id']] for r in m['profiles']['zero']['records']};perturb={r['state_id']:pred[r['state_id']] for r in m['profiles']['perturbations']['records']};details=[]
  for sid in sids:details+=score.score_structure(t.dest,m,model_id,sid,zeros,perturb)['details']
  write(t.dest/'metrics-detail.csv',details)
  save(t.dest/'summary.json',dict(model=model_id,DTR=float(np.mean([float(r['se']) for r in details if r['partition']=='full_canonical' and r['direction'] in ['tangent_1','tangent_2']]))))
  for sid in sids:t.compact(graph,m['combined_records'],sid,pred)
  material=m.get('material','CrI3' if 'CrI3' in str(graph) else 'NiBr2');audit,reason=audit_sid(material,sids);t.audit(audit,reason) if audit is not None else None;t.receipt['manifest']=dict(path=str(manifest),sha256=sha(manifest),records=m['combined_records']);t.finish()
if __name__=='__main__':
 storage_args();
 assert len(sys.argv)==4,'usage: formal-infer-slim.py CONFIG MANIFEST MODEL_ID'
 run(*sys.argv[1:])

