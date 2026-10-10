"""CPU-only, read-only source magnetic coverage analysis. All writes confined to OUT."""
import os
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph'); OUT=Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(OUT/'mpl'))
import sys,json,hashlib,zipfile,io,itertools,warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import to_cartesian,tangent_basis,from_cartesian
warnings.filterwarnings('ignore',message='An input array is constant')
protected={}; checks=[]; inventory=[]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def protect(p):
 p=Path(p).resolve();assert p.exists(),p
 if str(p) not in protected:
  protected[str(p)]=sha(p);print('HASH',p,flush=True)
 return p
def read(p):return json.loads(protect(p).read_text())
def csv(p):return pd.read_csv(protect(p))
def arr(z,i,f):return np.load(io.BytesIO(z.read(f'{i}:{f}.npy')),allow_pickle=False)
def digest(a):
 b=io.BytesIO();np.save(b,a,allow_pickle=False);return hashlib.sha256(b.getvalue()).hexdigest()
def save(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def checkpoint():save('preservation-check.json',dict(status='running',before=protected,after={},checks=checks))
def resolve_graph(p,material,profile=None):
 p=Path(p)
 if p.exists():return p
 if profile:
  base=ROOT/f'results/{material}/evaluations-v3'
  found=list(base.glob(f'**/inputs/{profile}/graph/*.npz'))
  if material=='CrI3':found=[f for f in found if 'magnetic-smoothness' in str(f)]
  if len(found)==1:return found[0]
  # Original migrated common benchmark location.
  for f in found:
   if 'capacity-scan-20260929' in str(f):return f
 raise FileNotFoundError(str(p))
def runbasis(run):
 if 'default128' in run:return 'G128'
 import re
 m=__import__('re').search(r'(gaussian|bessel)-n(\d+)',run)
 return ('G' if m[1]=='gaussian' else 'B')+m[2]
# Freeze interpretation before loading residual values.
(OUT/'decision-rule.md').write_text('判读标准（分析前固定）：覆盖距离越大、或方向覆盖越少，long/short R 比值应越大；多数 basis、seed 同号，并在结构内成立，才支持假设 B。相关接近零或符号不稳定不支持该解释。主口径为绝对局部构型；单原子和相对局部构型作稳健性分析。不以显著性阈值筛选指标或模型。所有区间是结构 cluster bootstrap 的描述性区间。\n')
wp=read(ROOT/'results/summaries/se-taylor-wide-v1/models-plan.json')
niroot=ROOT/'results/summaries/basis-seeds-followup-20261010-v1'
npplan=read(niroot/'models-plan.json')
# Provenance and split inventory for every included model.
models=[]
for m in wp:
 s=read(m['split']);models.append(dict(material='CrI3',model=m['id'],basis=m['basis'],stage=m['stage'],seed=m['seed'],split=m['split'],train=sorted(map(str,s['train'])),validate=sorted(map(str,s['validate']))))
for mat in ['CrI3','NiBr2']:
 for f in sorted((ROOT/f'results/{mat}/se-taylor-v1-fp64').glob('*/manifest.json')):
  run=f.parent.name;m=read(f)
  if mat=='CrI3':continue
  candidates=[ROOT/f'checkpoints/{mat}/{run}/dataset_split.json']
  candidates+=list((ROOT/f'runs/{mat}').glob(f'**/{run}/outputs/*/dataset_split.json'))
  sp=next((p for p in candidates if p.exists()),None)
  if sp is None:
   # runtime copies retain source training provenance via plan / train config
   cand=list((ROOT/f'runs/{mat}').glob(f'**/{run}*/outputs/*/dataset_split.json'))
   sp=next(iter(cand),None)
  assert sp is not None,(mat,run)
  s=read(sp);models.append(dict(material=mat,model=f'{mat}-{runbasis(run)}-'+('long' if run.endswith('-long') else 'short')+'-seed42',basis=runbasis(run),stage='long' if run.endswith('-long') else 'short',seed=42,split=str(sp),train=sorted(map(str,s['train'])),validate=sorted(map(str,s['validate']))))
for m in npplan:
 if m['material']!='NiBr2' or m.get('kind')!='best' or m['seed']==42:continue
 if m['basis']!='G96':continue
 source=Path(m['source_model']);candidates=[source.parent/'dataset_split.json',source/'dataset_split.json']
 # seed short provenance points to original training output
 prov=source.parent/'model-provenance.json'
 if prov.exists():
  pr=read(prov)
  if 'source_model' in pr:candidates.append(Path(pr['source_model']).parent/'dataset_split.json')
 sp=next((p for p in candidates if p.exists()),None)
 if sp is None:
  for p in (ROOT/'control').glob(f'*/**/NiBr2-G96-{m["stage"]}-seed{m["seed"]}/outputs/*/dataset_split.json'):
   sp=p;break
 assert sp is not None,m
 s=read(sp);models.append(dict(material='NiBr2',model=m['id']+( '-seed42' if m['seed']==42 else ''),basis=m['basis'],stage=m['stage'],seed=m['seed'],split=str(sp),train=sorted(map(str,s['train'])),validate=sorted(map(str,s['validate']))))
save('model-splits.json',models)
for mat in ['CrI3','NiBr2']:
 mm=[m for m in models if m['material']==mat];assert all(m['train']==mm[0]['train'] for m in mm),(mat,'split differs: separate handling required')
 print('SPLITS IDENTICAL',mat,len(mm),len(mm[0]['train']),flush=True)
# Residual rows normalized to common schema.
frames=[]
w=csv(ROOT/'results/summaries/se-taylor-wide-v1/directions.csv').rename(columns={'residual':'DTR','residual_norm':'R','response_norm':'S'})
w['material']='CrI3';w['protocol']='wide';w['direction']=w['azimuth_deg'].map(lambda a:f'az{int(a)}');frames.append(w)
for m,g in w.groupby('model'):inventory.append(dict(source='CrI3-wide',model=m,structures=g.structure_id.nunique(),directions=len(g),complete=len(g)==640,path=str(ROOT/'results/summaries/se-taylor-wide-v1/directions.csv')))
x=csv(ROOT/'results/summaries/se-taylor-v1-fp64-x64in/directions.csv');x=x[x.partition=='full_canonical'].copy();x['material']='CrI3';x['protocol']='x64in';x['model']=x.run.map(lambda r:f'CrI3-{runbasis(r)}-'+('long' if r.endswith('-long') else 'short')+'-seed42');x=x.rename(columns={'R_fp64_x64in':'R','S_fp64_x64in':'S','DTR_fp64_x64in':'DTR'});frames.append(x)
f=csv(ROOT/'results/summaries/se-taylor-v1-fp64/directions.csv');f=f[f.material=='NiBr2'].copy();f['protocol']='fp64';f['model']=f.run_id.map(lambda r:f'NiBr2-{runbasis(r)}-'+('long' if r.endswith('-long') else 'short')+'-seed42');f=f.rename(columns={'R_fp64':'R','S_fp64':'S','DTR_fp64':'DTR'});frames.append(f)
for g in [x,f]:
 for m,h in g.groupby('model'):inventory.append(dict(source=h.protocol.iloc[0],model=m,structures=h.structure_id.nunique(),directions=len(h),complete=len(h)==8,path='summary directions.csv'))
# Completed best-model NiBr2 wide only; ongoing trajectory evaluations are inventoried, never awaited.
for d in sorted((niroot/'NiBr2/jobs').iterdir()):
 files=sorted(d.glob('*/direction-residuals.csv'));complete=len(files)==20
 if '-epoch' in d.name:
  inventory.append(dict(source='NiBr2-wide-trajectory-excluded',model=d.name,structures=len(files),directions=36*len(files),complete=complete,path=str(d)));continue
 gg=[]
 for p in files:
  h=csv(p);cp=p.parent/'completion.json';done=cp.exists() and read(cp).get('done',False)
  assert done and len(h)==36,(p,done,len(h))
  h['model']=d.name if '-seed' in d.name else d.name+'-seed42';gg.append(h)
 inventory.append(dict(source='NiBr2-wide',model=d.name,structures=len(files),directions=sum(map(len,gg)),complete=complete,path=str(d)))
 if complete:
  h=pd.concat(gg);h=h.rename(columns={'residual':'DTR','residual_norm':'R','response_norm':'S'});h['material']='NiBr2';h['protocol']='wide';h['direction']=h.azimuth_deg.map(lambda a:f'az{int(a)}');frames.append(h)
data=pd.concat(frames,ignore_index=True);data['structure_id']=data.structure_id.astype(str)
for c in ['basis','stage','seed']:
 mapping={m['model']:m[c] for m in models};data[c]=data.model.map(mapping)
assert data.basis.notna().all(),data[data.basis.isna()].model.unique()
pd.DataFrame(inventory).to_csv(OUT/'data-inventory.csv',index=False)
# Cache all relevant original magnetic/geometry fields. No Hamiltonians loaded.
sources={};banks={};distributions=[];geocheck=[]
for mat in ['CrI3','NiBr2']:
 p=protect(ROOT/f'datasets/{mat}-graph/{mat}-mag.train-'+('HSwithM' if mat=='NiBr2' else 'HwithM')+'.memory.npz') if False else protect(ROOT/f'datasets/{mat}-graph/{mat}-mag.train-{ "HSwithM" if mat=="NiBr2" else "HwithM"}.memory.npz')
 mm=next(m for m in models if m['material']==mat);train=set(mm['train']);needed=train|set(data[data.material==mat].structure_id)
 dd={}
 with zipfile.ZipFile(p) as z:
  ids=arr(z,'__info__','all_structure_id').astype(str)
  for i,sid in enumerate(ids):
   if sid not in needed:continue
   v={f:arr(z,i,f) for f in ['magmom','pos','lattice','x']};v['index']=i;v['sid']=sid;v['u']=to_cartesian(v['magmom']);v['u']/=np.maximum(np.linalg.norm(v['u'],axis=1)[:,None],1e-30);v['active']=np.flatnonzero((v['magmom'][:,0]==1)&(v['magmom'][:,1]>1e-12));dd[sid]=v
 assert needed<=dd.keys();sources[mat]=dd
 mag=np.concatenate([dd[s]['magmom'][dd[s]['active']] for s in sorted(train)]);u=np.concatenate([dd[s]['u'][dd[s]['active']] for s in sorted(train)])
 hist,zb,pb=np.histogram2d(u[:,2],np.mod(np.arctan2(u[:,1],u[:,0]),2*np.pi),bins=[np.linspace(-1,1,13),np.linspace(0,2*np.pi,25)])
 row=dict(material=mat,train_structures=len(train),magnetic_atoms=len(mag),equal_area_grid='12 uniform cos(theta) x 24 uniform phi = 288 bins',occupied_fraction=np.mean(hist>0),magnitude_min=mag[:,1].min(),magnitude_median=np.median(mag[:,1]),magnitude_max=mag[:,1].max(),magnitude_q05=np.quantile(mag[:,1],.05),magnitude_q95=np.quantile(mag[:,1],.95),fraction_within_10deg_pmz=np.mean(np.abs(u[:,2])>=np.cos(np.deg2rad(10))),fraction_within_30deg_pmz=np.mean(np.abs(u[:,2])>=np.cos(np.deg2rad(30))),z_mean=u[:,2].mean(),max_bin_fraction=hist.max()/len(u));distributions.append(row)
 fig,ax=plt.subplots(figsize=(9,4));im=ax.pcolormesh(np.rad2deg(pb),zb,hist,cmap='viridis');ax.set(xlabel='phi (degree)',ylabel='cos(theta)',title=f'{mat}: training magnetic directions (equal area bins)');fig.colorbar(im,ax=ax,label='atoms');fig.tight_layout();fig.savefig(OUT/f'{mat}-training-directions.png',dpi=180);plt.close(fig)
 # Verify sibling prefix using geometry, without assuming ID semantics.
 for sid in sorted(needed-train):
  sib=sorted(s for s in train if '_' in sid and s.split('_')[0]==sid.split('_')[0]);v=dd[sid]
  geocheck.append(dict(material=mat,structure_id=sid,train_siblings=len(sib),same_lattice_siblings=sum(np.allclose(v['lattice'],dd[s]['lattice'],atol=1e-5) for s in sib),same_positions_siblings=sum(np.allclose(v['pos'],dd[s]['pos'],atol=1e-5) for s in sib),sibling_position_rms_median=float(np.median([np.sqrt(np.mean((v['pos']-dd[s]['pos'])**2)) for s in sib])) if sib else None))
pd.DataFrame(distributions).to_csv(OUT/'training-distribution.csv',index=False);pd.DataFrame(geocheck).to_csv(OUT/'validation-siblings.csv',index=False)
checkpoint()
# Local nearest magnetic shell, actual minimum image via neighboring lattice translations.
translations=np.array(list(itertools.product(range(-2,3),repeat=3)))
def shell(v,a):
 lat=v['lattice'].reshape(3,3);pos=v['pos'];active=v['active'];vec=[];indices=[]
 for b in active:
  delta=pos[b]-pos[a]+translations@lat;dist=np.linalg.norm(delta,axis=1)
  for j in np.flatnonzero(dist>1e-7):vec.append(delta[j]);indices.append(b)
 vec=np.array(vec);indices=np.array(indices);dist=np.linalg.norm(vec,axis=1);dmin=dist.min();sel=dist<=1.20*dmin
 vec=vec[sel];indices=indices[sel];order=np.lexsort((vec[:,2],np.mod(np.arctan2(vec[:,1],vec[:,0]),2*np.pi)))
 return np.r_[a,indices[order]],vec[order],float(dmin),float(dist[~sel].min())
def rel(u):
 i,j=np.triu_indices(len(u),1);return (u@u.T)[i,j]
for mat,dd in sources.items():
 train=next(m['train'] for m in models if m['material']==mat);uu=[];sidlist=[];atomlist=[];geoms=[];shellrows=[]
 for sid in train:
  v=dd[sid]
  for a in v['active']:
   ix,geom,dmin,dnext=shell(v,a);uu.append(v['u'][ix]);sidlist.append(sid);atomlist.append(a);geoms.append(geom);shellrows.append((dmin,dnext,len(ix)-1))
 nset=set(x.shape[0] for x in uu);assert len(nset)==1,(mat,nset)
 # Geometric point-group permutations: all shell permutations preserving idealized displacement Gram matrix within tolerance.
 geom=geoms[0];g=(geom/np.linalg.norm(geom,axis=1)[:,None]);gram=g@g.T;n=len(g)
 permutations=[]
 for pp in itertools.permutations(range(n)):
  if np.max(np.abs(gram-np.array(gram)[np.ix_(pp,pp)]))<.15:permutations.append(np.r_[0,np.array(pp)+1])
 perms=np.array(permutations);assert len(perms)>0
 # Enforce the same geometric arrangement to within distortions across the entire reference bank.
 maxerr=max(np.max(np.abs((g2/np.linalg.norm(g2,axis=1)[:,None])@(g2/np.linalg.norm(g2,axis=1)[:,None]).T-gram)) for g2 in geoms)
 assert maxerr<.15,(mat,maxerr)
 U=np.stack(uu);expanded=U[:,perms,:].reshape(-1,U.shape[1],3);owner=np.repeat(np.arange(len(U)),len(perms))
 arrays={'single':U[:,0,:],'absolute':expanded.reshape(len(expanded),-1)/np.sqrt(U.shape[1]),'relative':np.stack([rel(u) for u in expanded])/np.sqrt(U.shape[1]*(U.shape[1]-1)/2)}
 bank=dict(U=U,owner=owner,perms=perms,sids=np.array(sidlist),atoms=atomlist,arrays=arrays,trees={k:cKDTree(a) for k,a in arrays.items()},shell_stats=shellrows,gram=gram,max_geometry_gram_error=maxerr)
 banks[mat]=bank
 print('BANK',mat,'local',U.shape,'permutations',len(perms),'shell',np.min(shellrows,axis=0),np.max(shellrows,axis=0),flush=True)
 save(f'{mat}-local-bank-method.json',dict(neighbor_count=n,permutations=perms.tolist(),shell_cutoff='1.20 x nearest nonzero magnetic minimum-image distance; image translations [-2,2]^3',shell_min=np.min(shellrows,axis=0).tolist(),shell_max=np.max(shellrows,axis=0).tolist(),max_geometry_gram_error=maxerr))
def desc(u,kind):
 if kind=='single':return u[0]
 if kind=='absolute':return u.ravel()/np.sqrt(len(u))
 return rel(u)/np.sqrt(len(u)*(len(u)-1)/2)
def near(bank,q,kind,k=100,exclude=None):
 tree=bank['trees'][kind];own=np.arange(len(bank['U'])) if kind=='single' else bank['owner'];n=min(len(own),max(k*len(bank['perms'])*2,200))
 while True:
  dist,ix=tree.query(q,k=n);dist=np.atleast_1d(dist);ix=np.atleast_1d(ix);seen=set();sel=[]
  for d,j in zip(dist,ix):
   o=own[j]
   if o in seen or (exclude is not None and bank['sids'][o]==exclude):continue
   seen.add(o);sel.append((d,j,o))
   if len(sel)==k:break
  if len(sel)>=k or n==len(own):break
  n=min(len(own),n*2)
 return np.array([v[0] for v in sel]),bank['arrays'][kind][[v[1] for v in sel]]
# Leave-one-structure-out reference distances, aggregated over all magnetic centers.
loo={}
for mat,b in banks.items():
 for kind in ['single','absolute','relative']:
  vals={}
  for i,u in enumerate(b['U']):
   d,_=near(b,desc(u,kind),kind,k=1,exclude=b['sids'][i]);vals.setdefault(b['sids'][i],[]).append(d[0])
  loo[mat,kind]=np.array([np.mean(v) for v in vals.values()]);pd.DataFrame([dict(material=mat,kind=kind,structure_id=s,distance=np.mean(v)) for s,v in vals.items()]).to_csv(OUT/f'{mat}-{kind}-training-loo.csv',index=False)
 print('LOO DONE',mat,flush=True)
