"""SWA StandardCheckpointer construction, with weighted parameters and A states."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,shutil,hashlib,math
from pathlib import Path
import jax,numpy as np,orbax.checkpoint as ocp
from tree_check import restore,inspect,digest
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1]
sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
from submit import submit

def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def frozen():assert sha(C/'predeclared.md')==json.loads((C/'predeclared-sha256.json').read_text())['sha256']
def save_tree(root,typ,ep,tree,source):
 dest=root/typ/'best.pytree'/f'epoch_{ep}';dest.mkdir(parents=True)
 with ocp.StandardCheckpointer() as c:c.save(dest/'default',tree)
 src=Path(source['source_model'])/typ/f"{source['kind']}.pytree"/f"epoch_{source['epoch']}"
 for f in src.iterdir():
  if f.is_file():shutil.copy2(f,dest/f.name)
 with ocp.StandardCheckpointer() as c:restored=c.restore(dest/'default')
 assert inspect(restored)==inspect(tree)
 assert digest(restored)==digest(tree),'Saved tree failed byte-exact roundtrip'
 return restored

def main():
 assert os.environ.get('SLURM_JOB_ID');frozen();assert json.loads((C/'config-whitelist-check.json').read_text())['passed']
 ms=json.loads((C/'endpoints.json').read_text());models=[];dist={};hashes={};endchecks={}
 for m in ms:
  src=Path(m['source_model']);files=[src/'train.toml',src/'variables.json',Path(m['split'])]
  for typ in ['params','states']:files += [f for f in (src/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file()]
  for f in files:hashes[str(f)]=sha(f)
 save(C/'source-sha256-before-build.json',hashes)
 for name,pair in [('A',ms[:2]),('B',ms[2:])]:
  a,b=[restore(m,'params') for m in pair];assert inspect(a)==inspect(b);assert jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b)
  states=restore(pair[0],'states');assert all(v['path'].startswith("[0][1]['inner_states']") or v['path']=="[1]['count']" for v in inspect(states))
  sums={}
  for (path,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(b)[0]):
   xx=np.asarray(x).astype(np.float64);yy=np.asarray(y).astype(np.float64);assert np.isfinite(xx).all() and np.isfinite(yy).all();v=sums.setdefault(jax.tree_util.keystr(path[:1]),[0.,0.,0.,0.]);v[0]+=float(np.vdot(xx,xx));v[1]+=float(np.vdot(yy,yy));v[2]+=float(np.vdot(xx,yy));v[3]+=float(np.vdot(xx-yy,xx-yy))
  def stats(v):return dict(norm_A=math.sqrt(v[0]),norm_B=math.sqrt(v[1]),dot_AB=v[2],cosine_similarity=v[2]/math.sqrt(v[0]*v[1]) if v[0]*v[1] else None,norm_difference=math.sqrt(v[3]),relative_distance=math.sqrt(v[3]/v[0]) if v[0] else None)
  dist[name]=dict(overall=stats([sum(v[i] for v in sums.values()) for i in range(4)]),top_level_modules={k:stats(v) for k,v in sums.items()});save(C/'weight-distance.json',dist)
  for i in range(11):
   alpha=i/10;ident=f'{name}-alpha-{i:02d}';model=E/'models'/ident/'model';model.mkdir(parents=True)
   for f in ['train.toml','variables.json']:shutil.copy2(Path(pair[0]['source_model'])/f,model/f)
   if i in [0,10]:tree=a if i==0 else b
   else:
    def linear(x,y):
     x=np.asarray(x);y=np.asarray(y)
     if np.issubdtype(x.dtype,np.inexact):z=((1-alpha)*x.astype(np.float64)+alpha*y.astype(np.float64)).astype(x.dtype)
     else:assert np.array_equal(x,y);z=x
     assert np.isfinite(z).all();return z
    tree=jax.tree_util.tree_map(linear,a,b)
   ep=pair[0]['epoch'];source=pair[1] if i==10 else pair[0]
   actual=save_tree(model,'params',ep,tree,source);save_tree(model,'states',ep,states,pair[0])
   m=dict(id=ident,path=name,alpha=alpha,source_model=str(model),kind='best',epoch=ep,material='NiBr2',split=pair[0]['split'],dataloader=pair[0]['dataloader'],states_policy='endpoint A optimizer states',endpoint_epochs=[x['epoch'] for x in pair],endpoint_checkpoint_kind=pair[0]['kind'],params_sha256=digest(actual)['sha256'])
   if i in [0,10]:
    expected=digest(a if i==0 else b);observed=digest(actual);assert expected==observed
    endchecks[ident]=dict(passed=True,original=source,original_params=expected,built_params=observed)
   models.append(m);save(model.parent/'provenance.json',m);print('BUILT',ident,flush=True)
 for path,h in hashes.items():assert sha(Path(path))==h,('Source changed',path)
 save(C/'source-sha256-after-build.json',dict(unchanged=True,files=hashes));save(C/'endpoint-build-check.json',endchecks);save(C/'models.json',models);frozen()
 jobs=[]
 for i,m in enumerate(models):
  if m['alpha'] in [0.,1.]:jobs.append(submit(E,f'wi-endpoint-{i}','evaluate.py',['infer',i],array='6-7',hours=12,mem='16G',cpus=4))
 gate=submit(E,'wi-endpoint-gate','evaluate.py',['gate'],dep=jobs,hours=2,mem='8G',cpus=1)
 save(C/'endpoint-evaluation-submission.json',dict(jobs=jobs,gate_job=gate));save(C/'status.json',dict(status='endpoint_validation',build_job=os.environ['SLURM_JOB_ID'],endpoint_jobs=jobs,gate_job=gate))
if __name__=='__main__':main()
