"""Reuse prior StandardCheckpointer construction; all outputs remain in radius experiment."""
import os,sys,json,math,shutil
from pathlib import Path
C=Path(__file__).resolve().parent;E=C.parent
sys.path.insert(0,str(C))
from previous_build import restore,inspect,digest,save_tree,save,sha,frozen
import jax,numpy as np
from submission import submit

def main():
 assert os.environ.get('SLURM_JOB_ID');frozen()
 endpoints=json.loads((C/'endpoints.json').read_text());byep={m['epoch']:m for m in endpoints};fixed=byep[1246];hashes={}
 for m in endpoints:
  src=Path(m['source_model']);files=[src/'train.toml',src/'variables.json',Path(m['split'])]
  for typ in ['params','states']:files += [f for f in (src/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file()]
  hashes.update({str(f):sha(f) for f in files})
 save(C/'source-sha256-before-build.json',hashes)
 trees={ep:restore(m,'params') for ep,m in byep.items()};b=trees[1246];states=restore(fixed,'states');si=inspect(states)
 assert all(v['path'].startswith("[0][1]['inner_states']") or v['path']=="[1]['count']" for v in si),'Unclassified states: stop'
 checks={};dist={}
 for ep,a in trees.items():
  if ep==1246:continue
  ok=inspect(a)==inspect(b) and jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b)
  checks[str(ep)]=dict(compatible=ok,A=inspect(a),B=inspect(b));save(C/'tree-inspection.json',dict(pairs=checks,states_1246=si))
  assert ok,f'{ep}: params path/shape/dtype mismatch: stop without alignment'
  sums={}
  for (path,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(b)[0]):
   xx=np.asarray(x).astype(np.float64);yy=np.asarray(y).astype(np.float64);assert np.isfinite(xx).all() and np.isfinite(yy).all()
   v=sums.setdefault(jax.tree_util.keystr(path[:1]),[0.,0.,0.,0.]);v[0]+=float(np.vdot(xx,xx));v[1]+=float(np.vdot(yy,yy));v[2]+=float(np.vdot(xx,yy));v[3]+=float(np.vdot(xx-yy,xx-yy))
  def stats(v):return dict(norm_A=math.sqrt(v[0]),norm_B=math.sqrt(v[1]),dot_AB=v[2],cosine_similarity=v[2]/math.sqrt(v[0]*v[1]),norm_difference=math.sqrt(v[3]),relative_distance=math.sqrt(v[3]/v[0]))
  dist[str(ep)]=dict(overall=stats([sum(v[i] for v in sums.values()) for i in range(4)]),top_level_modules={k:stats(v) for k,v in sums.items()})
 save(C/'weight-distance.json',dist)
 models=[];pairs=[];endchecks={}
 def build(ident,tree,ep,alpha,source,endpoint=False):
  model=E/'models'/ident/'model';model.mkdir(parents=True)
  for f in ['train.toml','variables.json']:shutil.copy2(Path(fixed['source_model'])/f,model/f)
  actual=save_tree(model,'params',1246,tree,source);ss=save_tree(model,'states',1246,states,fixed);assert digest(ss)==digest(states)
  m=dict(id=ident,path=str(ep),alpha=alpha,source_model=str(model),kind='best',epoch=1246,material='NiBr2',split=fixed['split'],dataloader=fixed['dataloader'],states_policy='epoch1246 optimizer states',endpoint_epochs=[ep,1246],is_endpoint=endpoint,params_sha256=digest(actual)['sha256'])
  if endpoint:
   expected=digest(tree);observed=digest(actual);assert observed==expected
   endchecks[ident]=dict(passed=True,original=source,original_params=expected,built_params=observed)
  models.append(m);save(model.parent/'provenance.json',m);print('BUILT',ident,flush=True)
  return ident
 common=build('endpoint-1246',b,1246,1.,fixed,True)
 for ep in [1157,1068,979,890,801]:
  if ep not in trees:continue
  a=trees[ep];ids=[]
  for alpha in [0.,.2,.4,.5,.6,.8,1.]:
   if alpha==1.:ids.append(common);continue
   if alpha==0.:tree=a
   else:
    def linear(x,y):
     x=np.asarray(x);y=np.asarray(y)
     if np.issubdtype(x.dtype,np.inexact):z=((1-alpha)*x.astype(np.float64)+alpha*y.astype(np.float64)).astype(x.dtype)
     else:assert np.array_equal(x,y);z=x
     assert np.isfinite(z).all();return z
    tree=jax.tree_util.tree_map(linear,a,b)
   ids.append(build(f'pair-{ep}-a{int(round(alpha*100)):03d}',tree,ep,alpha,byep[ep] if alpha==0. else fixed,alpha==0.))
  pairs.append(dict(epoch_A=ep,epoch_B=1246,alphas=[0.,.2,.4,.5,.6,.8,1.],models=ids))
 for path,h in hashes.items():assert sha(Path(path))==h,('Source changed',path)
 save(C/'source-sha256-after-build.json',dict(unchanged=True,files=hashes));save(C/'endpoint-build-check.json',endchecks);save(C/'models.json',models);save(C/'pairs.json',pairs);frozen()
 jobs=[]
 for i,m in enumerate(models):
  if not m['is_endpoint']:continue
  for mode in ['built','original']:
   jobs.append(submit(E,f'wir-endpoint-{i}-{mode}','evaluate.py',['endpoint',i,mode],array='6-7',hours=12,mem='16G',cpus=4))
 gate=submit(E,'wir-endpoint-gate','evaluate.py',['gate'],dep=jobs,dep_type='afterany',hours=2,mem='8G',cpus=1)
 save(C/'endpoint-evaluation-submission.json',dict(jobs=jobs,gate_job=gate));save(C/'status.json',dict(status='endpoint_validation',build_job=os.environ['SLURM_JOB_ID'],endpoint_jobs=jobs,gate_job=gate))
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save(C/'status.json',dict(status='stopped_build_error',error=repr(exc),job_id=os.environ.get('SLURM_JOB_ID')))
  raise
