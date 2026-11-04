from common_local import *
import sys,math,shutil,numpy as np,jax
sys.path.insert(0,str(R/'experiments/weight-interpolation-radius-20261104-v1/control'))
from tree_check import restore,inspect,digest
from previous_build import save_tree
BASE=dict(source_model=str(SRC/'model'),kind='latest',epoch=1246)

def distance(model,name):
 a=restore(BASE,'params');b=restore(model,'params');assert inspect(a)==inspect(b);assert jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b);sums={}
 for (path,x),(_,y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],jax.tree_util.tree_flatten_with_path(b)[0]):
  xx=np.asarray(x).astype(np.float64);yy=np.asarray(y).astype(np.float64);assert np.isfinite(xx).all() and np.isfinite(yy).all();v=sums.setdefault(jax.tree_util.keystr(path[:1]),np.zeros(4));v+=np.array([np.vdot(xx,xx),np.vdot(yy,yy),np.vdot(xx,yy),np.vdot(yy-xx,yy-xx)])
 def stats(v):return dict(reference_norm=math.sqrt(v[0]),norm=math.sqrt(v[1]),difference_norm=math.sqrt(v[3]),relative_norm=math.sqrt(v[3]/v[0]) if v[0] else None,cosine=v[2]/math.sqrt(v[0]*v[1]) if v[0]*v[1] else None)
 value=dict(overall=stats(sum(sums.values())),top_level_modules={k:stats(v) for k,v in sums.items()},params_digest=digest(b)['sha256']);save(C/'distances'/f'{name}.json',value);return value

def build(ident,terms,label_N,label_P):
 # terms: [(coefficient, task model record)] for theta0 + sum coefficient*(theta_i-theta0).
 a=restore(BASE,'params');trees=[restore(m,'params') for coef,m in terms]
 for t in trees:assert inspect(t)==inspect(a) and jax.tree_util.tree_structure(t)==jax.tree_util.tree_structure(a)
 def combine(*xs):
  arrays=[np.asarray(x) for x in xs];x=arrays[0]
  if not np.issubdtype(x.dtype,np.inexact):
   assert all(np.array_equal(x,y) for y in arrays[1:]);return x
  z=x.astype(np.float64)
  for (coef,_),y in zip(terms,arrays[1:]):z=z+coef*(y.astype(np.float64)-x.astype(np.float64))
  z=z.astype(x.dtype);assert np.isfinite(z).all();return z
 b=a if all(coef==0 for coef,_ in terms) else jax.tree_util.tree_map(combine,a,*trees)
 model=E/'models'/ident/'model';model.mkdir(parents=True,exist_ok=True)
 for f in ['train.toml','variables.json']:shutil.copy2(SRC/'model'/f,model/f)
 observed=save_tree(model,'params',1246,b,BASE);states=restore(BASE,'states');save_tree(model,'states',1246,states,BASE)
 if ident=='lambda-000':
  assert digest(observed)==digest(a);save(C/'lambda-zero-endpoint.json',dict(passed=True,source=digest(a),built=digest(observed)))
 m=dict(id=ident,source_model=str(model),kind='best',epoch=1246,material='NiBr2',split=str(SRC/'dataset_split.json'),dataloader=load(C/'run-manifest.json')['dataloader'],alpha=.5,direct_checkpoint=True,label_N=label_N,label_P=label_P)
 save(C/'model-records'/f'{ident}.json',m);return m

def optimizer_check(m):
 state=restore(m,'states');counts=[]
 for path,x in jax.tree_util.tree_flatten_with_path(state)[0]:
  key=jax.tree_util.keystr(path);a=np.asarray(x)
  if a.size==1 and ('count' in key or 'step' in key):counts.append(dict(path=key,value=int(a.item())))
 assert counts and all(r['value']==m['new_epoch']*300 for r in counts),(m['id'],counts)
 save(C/'optimizer-checks'/f"{m['id']}.json",dict(passed=True,new_epoch=m['new_epoch'],expected_steps=m['new_epoch']*300,counters=counts))
