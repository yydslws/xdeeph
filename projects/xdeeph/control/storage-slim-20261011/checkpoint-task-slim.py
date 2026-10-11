"""New CrI3 checkpoint inference/scoring lifecycle; legacy definitions preserved.
NiBr2 exchange needs its spectra stage before deletion and is rejected here.
"""
import os,sys,json,importlib.util,tomllib,zipfile
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
from storage_slim import Task,save,write,protect,audit_sid,sha
spec=importlib.util.spec_from_file_location('legacy_checkpoint',R/'control/checkpoint-learning-20261010-v1/task.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
import numpy as np

def run(index,dest=None):
 plan=old.read(old.C/'plan.json');p=plan['points'][index]
 assert p['material']=='CrI3','NiBr2 requires spectrum/attribution pipeline completion; do not delete raw with point-only scoring'
 dest=Path(dest or B/'new-results'/Path(p['directory']).name)
 with Task(f'checkpoint-{index}',dest,peak_bytes=16*2**30) as t:
  t.hashes.update(protect([R/'HANDOFF.md',old.C/'plan.json',p['manifest'],p['template'],p['graph']]))
  model=t.model(p['source'],p['epoch'],p['mode']);cfg=tomllib.loads(Path(p['template']).read_text());cfg['system']['random_seed']=p['seed'];cfg['model'].update(model_dir=str(model),load_model_type=p['mode'],load_model_epoch=p['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1;cfg['process']['infer'].update(target_symmetrize=True,standardize_gauge=False)
  idx=t.infer(cfg,p['graph']);m=old.read(p['manifest']);assert set(idx)=={r['state_id'] for r in m['combined_records']}|set(plan['Cr_validation'])
  zero={r['state_id']:idx[r['state_id']] for r in m['profiles']['zero']['records']};perturb={r['state_id']:idx[r['state_id']] for r in m['profiles']['perturbations']['records']};details=[]
  for s in m['structures']:details+=old.score.score_structure(t.dest,m,p['label'],s['structure_id'],zero,perturb)['details']
  selected=[r for r in details if r['partition']=='full_canonical' and r['direction'] in ['tangent_1','tangent_2']];assert len(selected)==8
  result={k:p[k] for k in ['label','material','basis','seed','epoch','mode','final_epoch','logged_validation_mae']};result['DTR']=float(np.mean([float(r['se']) for r in selected]));write(t.dest/'DTR-details.csv',details)
  mae=old.cr_mae(p,plan,idx);result['validation_mae']=float(np.mean([r['MAE'] for r in mae]));write(t.dest/'validation-MAE.csv',mae);save(t.dest/'summary.json',result)
  with zipfile.ZipFile(p['graph']) as z:ids=list(map(str,old.read_npy(z,'__info__:all_structure_id.npy')))
  positions={s:i for i,s in enumerate(ids)}
  rec=m['combined_records'];sids=[s['structure_id'] for s in m['structures']]
  for sid in sids:t.compact(p['graph'],rec,sid,idx,positions)
  # Retain compact validation predictions too: manifest does not contain these states.
  for sid in plan['Cr_validation']:
   if sid not in sids:t.compact(p['graph'],[dict(state_id=sid,source_id=sid,kind='validation')],sid,idx,positions)
  audit,reason=audit_sid('CrI3',sids);t.audit(audit,reason);t.receipt['manifest']=dict(path=p['manifest'],sha256=sha(p['manifest']),records=rec)
  t.finish()
 return t.dest
if __name__=='__main__':run(int(sys.argv[1]))
