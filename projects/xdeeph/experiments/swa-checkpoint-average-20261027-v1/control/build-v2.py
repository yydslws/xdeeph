import sys
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
from shared import *
import re,shutil,hashlib
import jax
import orbax.checkpoint as ocp
from submit import submit
E=Path(__file__).resolve().parents[1];C=E/'control'
SRC=R/'experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model'

def restore(typ,ep):
 with ocp.StandardCheckpointer() as c:return c.restore(SRC/typ/'latest.pytree'/f'epoch_{ep}'/'default')
def average(trees):
 flat=[jax.tree_util.tree_flatten(t) for t in trees];assert all(f[1]==flat[0][1] for f in flat)
 out=[]
 for vals in zip(*(f[0] for f in flat)):
  ar=[np.asarray(v) for v in vals];assert all(v.shape==ar[0].shape and v.dtype==ar[0].dtype for v in ar)
  if np.issubdtype(ar[0].dtype,np.inexact):
   dt=np.complex128 if np.iscomplexobj(ar[0]) else np.float64
   val=np.mean(np.stack(ar).astype(dt),axis=0).astype(ar[0].dtype)
  else:
   assert all(np.array_equal(ar[0],v) for v in ar),'Non-float state differs; no silent average'
   val=ar[0]
  assert np.isfinite(val).all();out.append(val)
 return jax.tree_util.tree_unflatten(flat[0][1],out)
def inspect(tree):
 return [dict(path=jax.tree_util.keystr(path),shape=list(np.asarray(a).shape),dtype=str(np.asarray(a).dtype),size=np.asarray(a).size) for path,a in jax.tree_util.tree_flatten_with_path(tree)[0]]
def save_tree(root,typ,ep,tree):
 dest=root/typ/'best.pytree'/f'epoch_{ep}';dest.mkdir(parents=True)
 with ocp.StandardCheckpointer() as c:c.save(dest/'default',tree)
 for file in (SRC/typ/'latest.pytree'/f'epoch_{ep}').iterdir():
  if file.is_file():shutil.copy2(file,dest/file.name)
 with ocp.StandardCheckpointer() as c:restored=c.restore(dest/'default')
 for a,b in zip(jax.tree_util.tree_leaves(tree),jax.tree_util.tree_leaves(restored)):assert np.array_equal(np.asarray(a),np.asarray(b))

def main():
 assert os.environ.get('SLURM_JOB_ID');setup(E)
 hist={int(e):float(v) for e,v in re.findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',(SRC.parent/'deepx.log').read_text())}
 epochs=sorted(int(q.name[6:]) for q in (SRC/'params/latest.pytree').glob('epoch_*') if int(q.name[6:])!=1)
 schemes={'last3':epochs[-3:],'last5':epochs[-5:],'second_half':[e for e in epochs if e>=max(hist)/2]}
 params={};states={};hashes={}
 for ep in sorted(set(sum(schemes.values(),[]))):
  for typ,trees in [('params',params),('states',states)]:
   path=SRC/typ/'latest.pytree'/f'epoch_{ep}'
   hashes.update({str(q):p.slim.sha(q) for q in path.rglob('*') if q.is_file()});trees[ep]=restore(typ,ep)
  print('RESTORED',ep,flush=True)
 last=epochs[-1];leaves=inspect(states[last]);state_equal=all(all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(states[last]),jax.tree_util.tree_leaves(states[e]))) for e in states)
 save(C/'tree-inspection.json',dict(params=inspect(params[last]),states=leaves,state_leaf_count=len(leaves),states_identical_across_points=state_equal,norm_candidates=[r for r in leaves if not r['path'].startswith("[0][1]['inner_states']") and any(k in r['path'].lower() for k in ['norm','mean','var','avg'])],note='Both states policies evaluated explicitly even when equal; empty states means no saved normalization statistics',schemes=schemes,periodic_epochs=epochs))
 models=[];fingerprints={}
 assert all(r['path'].startswith("[0][1]['inner_states']") or r['path']=="[1]['count']" for r in leaves),'Unclassified states: stop and inspect before choosing policy'
 inspection=load(C/'tree-inspection.json');inspection.update(all_states_are_optimizer_state=True,normalization_runtime_statistic_paths=[],average_states_applicable=False,states_policy_reason='All nonempty leaves are optax Adam/Muon moments, optimizer counters, or scheduler count; layernorm names under optimizer mu/nu are parameter moment paths, not forward normalization statistics. Inference has no saved normalization running buffers to average.');save(C/'tree-inspection.json',inspection)
 for name,es in schemes.items():
  ep=es[-1];best=min(es,key=lambda e:(hist[e],-e))
  for policy in ['last_states','best_single']:
   ident='SWA-'+name+'-'+policy;model=E/'models-repair-v2'/ident/'model';model.mkdir(parents=True)
   for file in ['train.toml','variables.json']:shutil.copy2(SRC/file,model/file)
   selected=best if policy=='best_single' else ep
   pt=params[best] if policy=='best_single' else average([params[e] for e in es]);st=states[best] if policy=='best_single' else states[ep] if policy=='last_states' else average([states[e] for e in es])
   save_tree(model,'params',selected,pt);save_tree(model,'states',selected,st)
   h=hashlib.sha256()
   for tree in [pt,st]:
    h.update(str(jax.tree_util.tree_structure(tree)).encode())
    for leaf in jax.tree_util.tree_leaves(tree):
     ar=np.asarray(leaf);h.update(str((ar.shape,str(ar.dtype))).encode());h.update(ar.tobytes())
   fingerprint=h.hexdigest();alias=fingerprints.setdefault(fingerprint,ident)
   m=dict(id=ident,source_model=str(model),epoch=selected,kind='best',material='NiBr2',split=str(SRC.parent/'dataset_split.json'),epochs=es,scheme=name,states_policy=policy,interval_best_epoch=best,interval_best_validation_mae=hist[best],tree_sha256=fingerprint,evaluate_as=alias);models.append(m)
   save(model.parent/'provenance.json',m);print('BUILT',ident,flush=True)
 p.slim.verify(hashes);save(C/'source-sha256.json',dict(unchanged=True,files=hashes));save(C/'models.json',models)
 # Submit only after all new trees have roundtripped successfully.
 jobs=[]
 for mi,m in enumerate(models):
  if m['evaluate_as']!=m['id']:continue
  jobs.append(submit(E,f'swa-mae-energy-{mi}','evaluate.py',['infer',mi],array='0-7',hours=12,mem='16G',cpus=4))
  jobs.append(submit(E,f'swa-response-{mi}','evaluate.py',['response',mi],array='0-3',hours=24,mem='16G',cpus=8))
 final=submit(E,'swa-report','evaluate.py',['report'],dep=jobs,hours=3,mem='8G',cpus=1)
 save(C/'evaluation-submission.json',dict(jobs=jobs,report_job=final))
if __name__=='__main__':main()
