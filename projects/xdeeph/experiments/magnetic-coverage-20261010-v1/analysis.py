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
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()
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
def profile_archive(m,profile,mat):
 p=Path(m['profiles'][profile]['graph_path'])
 if not p.exists() and m.get('combined_graph'):p=Path(m['combined_graph'])
 p=resolve_graph(p,mat,profile);z=zipfile.ZipFile(protect(p));ids=arr(z,'__info__','all_structure_id').astype(str);return z,{sid:i for i,sid in enumerate(ids)}
def runbasis(run):
 if 'default128' in run:return 'G128'
 import re
 m=__import__('re').search(r'(gaussian|bessel)-n(\d+)',run)
 return ('G' if m[1]=='gaussian' else 'B')+m[2]
protect(ROOT/'HANDOFF.md')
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
 p=protect(ROOT/f'datasets/{mat}-graph/{mat}-mag.train-{ "HSwithM" if mat=="NiBr2" else "HwithM"}.memory.npz')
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
import pickle
with (OUT/'geometry-stage.pkl').open('wb') as f:pickle.dump(dict(protected=protected,checks=checks,inventory=inventory,models=models,data=data,sources=sources,banks=banks,distributions=distributions,geocheck=geocheck,loo=loo),f)
# Read exact retained perturbations. NiBr2 wide graph was intentionally not materialized;
# reproduce Rodrigues floats and validate every manifest magmom hash instead.
def rotated_m(base,atom,tangent,chord,sign):
 vectors=to_cartesian(base);vector=vectors[atom];radius=np.linalg.norm(vector);radial=vector/radius;axis=np.cross(radial,tangent);axis/=np.linalg.norm(axis);angle=sign*2*np.arcsin(chord/(2*radius))
 changed=(vector*np.cos(angle)+np.cross(axis,vector)*np.sin(angle))
 vectors[atom]=changed;sph=from_cartesian(base,vectors);m=base.copy();m[atom,1:]=sph[atom,1:];m[atom,1]=base[atom,1];return m
states={};centers=[]
for mat,proto in data[['material','protocol']].drop_duplicates().itertuples(index=False):
 for sid in sorted(set(data[(data.material==mat)&(data.protocol==proto)].structure_id)):
  v=sources[mat][sid];base=v['magmom'];records_by_dir={}
  if proto=='wide':
   mp=ROOT/f'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/inputs/{sid}/manifest.json' if mat=='CrI3' else niroot/f'NiBr2/inputs/{sid}/manifest.json'
   m=read(mp);assert m['source_graph_index']==v['index'];gp=Path(m['graph']);z=zipfile.ZipFile(protect(gp)) if gp.exists() else None
   for i,r in enumerate(m['records']):
    if z is not None:a=arr(z,i,'magmom')
    elif r['kind']=='zero':a=base.astype(np.float64)
    else:
     atom=r['atom'];_,t1,t2=tangent_basis(to_cartesian(base)[atom]);az=np.deg2rad(r['azimuth_deg']);a=rotated_m(base.astype(np.float64),atom,np.cos(az)*t1+np.sin(az)*t2,r['absolute_step'],r['sign'])
    assert digest(a)==r['magmom_sha256'],(mat,sid,r['state_id'],'magmom hash mismatch')
    if r['kind']=='zero':center=a
    else:records_by_dir.setdefault((int(r['atom']),f'az{int(r["azimuth_deg"])}'),[]).append(a)
   if z:z.close()
   checks.append(dict(material=mat,protocol=proto,structure=sid,states=len(m['records']),all_magmom_hashes_match=True,graph_present=gp.exists()))
  else:
   folder='se-taylor-v1-fp64-x64in' if proto=='x64in' else 'se-taylor-v1-fp64';mp=ROOT/f'results/{mat}/{folder}/capacity-scan-gaussian-n96/manifest.json';m=read(mp)
   structure=next(s for s in m['structures'] if s['structure_id']==sid);atom=structure['target_magnetic_atom']
   for profile in ['zero','perturbations']:
    pr=m['profiles'][profile];z,stateidx=profile_archive(m,profile,mat)
    for i,r in enumerate(pr['records']):
     if r['source_id']!=sid:continue
     if profile=='zero' or r['direction'] in ['tangent_1','tangent_2']:
      a=arr(z,stateidx[r['state_id']],'magmom');assert digest(a)==r['magmom_sha256'],(mp,r['state_id'])
      if profile=='zero':center=a
      else:
       records_by_dir.setdefault((atom,r['direction']),[]).append(a)
       _,t1,t2=tangent_basis(to_cartesian(base)[atom]);t=t1 if r['direction']=='tangent_1' else t2
       rebuilt=rotated_m(base.copy(),atom,t,r['absolute_step'],r['sign'])
       assert np.allclose(to_cartesian(rebuilt),to_cartesian(a),atol=3e-6),(mat,sid,r['state_id'])
    z.close()
   checks.append(dict(material=mat,protocol=proto,structure=sid,all_saved_hashes_match=True,reconstructed_cartesian_tolerance=3e-6))
  for (atom,direction),aa in records_by_dir.items():
   assert len(aa)==6,(mat,proto,sid,atom,direction,len(aa))
   states[mat,proto,sid,atom,direction]=[center]+aa
  # Center distance is mean local nearest-reference distance over all active atoms.
  b=banks[mat];u=to_cartesian(center);u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-30)
  for kind in ['single','absolute','relative']:
   ds=[]
   for atom in v['active']:
    ix,geom,_,_=shell(v,atom);d,_=near(b,desc(u[ix],kind),kind,k=1);ds.append(d[0])
   val=np.mean(ds);ref=loo[mat,kind];sib=next(g['train_siblings'] for g in geocheck if g['material']==mat and g['structure_id']==sid)
   centers.append(dict(material=mat,protocol=proto,structure_id=sid,kind=kind,center_distance=val,training_loo_percentile=100*np.mean(ref<=val),train_siblings=sib,training_loo_median=np.median(ref),training_loo_q95=np.quantile(ref,.95)))
pd.DataFrame(centers).to_csv(OUT/'validation-centers.csv',index=False);checkpoint()
coverage=[]
for count,((mat,proto,sid,atom,direction),aa) in enumerate(states.items()):
 v=sources[mat][sid];ix,geom,dmin,dnext=shell(v,atom);b=banks[mat]
 assert np.max(np.abs((geom/np.linalg.norm(geom,axis=1)[:,None])@(geom/np.linalg.norm(geom,axis=1)[:,None]).T-b['gram']))<.15
 us=[]
 for a in aa:
  u=to_cartesian(a);u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-30);us.append(u[ix])
 az=float(direction[2:]) if direction.startswith('az') else (0. if direction=='tangent_1' else 90.)
 _,t1,t2=tangent_basis(us[0][0]);t=np.cos(np.deg2rad(az))*t1+np.sin(np.deg2rad(az))*t2
 ep=us[0].copy();em=us[0].copy();ep[0]=np.cos(1e-5)*ep[0]+np.sin(1e-5)*t;em[0]=np.cos(1e-5)*em[0]-np.sin(1e-5)*t
 row=dict(material=mat,protocol=proto,structure_id=sid,atom=atom,direction=direction,azimuth_deg=az,neighbors=len(ix)-1,shell_distance_min=dmin,shell_next_min=dnext,max_rotation_deg=max(np.rad2deg(np.arccos(np.clip(np.dot(u[0],us[0][0]),-1,1))) for u in us))
 for kind in ['single','absolute','relative']:
  qs=np.array([desc(u,kind) for u in us]);q=qs[0];dd,nn=near(b,q,kind,k=100)
  pdist=[near(b,p,kind,k=1)[0][0] for p in qs];conv=lambda a:np.rad2deg(2*np.arcsin(np.clip(np.asarray(a)/2,0,1))) if kind=='single' else np.asarray(a)
  row[kind+'_path_max']=float(conv(pdist).max());row[kind+'_path_mean']=float(conv(pdist).mean());row[kind+'_center']=float(conv(dd[0]));grad=(desc(ep,kind)-desc(em,kind))/(2e-5);norm=np.linalg.norm(grad);unit=grad/norm if norm>1e-12 else np.zeros_like(grad)
  delta=nn-q;proj=np.abs(delta@unit);frac=np.divide(proj,np.linalg.norm(delta,axis=1),out=np.zeros(len(delta)),where=np.linalg.norm(delta,axis=1)>1e-12)
  for k in [10,30,100]:
   row[f'{kind}_knn{k}_distance']=float(np.mean(conv(dd[:k])));row[f'{kind}_k{k}_projection']=float(np.sqrt(np.mean(proj[:k]**2)));row[f'{kind}_k{k}_fraction']=float(np.mean(frac[:k]));row[f'{kind}_k{k}_scarcity']=-float(np.mean(frac[:k]))
  ce=next(c for c in centers if c['material']==mat and c['protocol']==proto and c['structure_id']==sid and c['kind']==kind);row[kind+'_structure_center']=ce['center_distance'];row[kind+'_structure_percentile']=ce['training_loo_percentile'];row['train_siblings']=ce['train_siblings']
 coverage.append(row)
 if count%100==0:print('COVERAGE',count,len(states),flush=True)
cv=pd.DataFrame(coverage);cv.to_csv(OUT/'coverage-geometry.csv',index=False)
keys=['material','protocol','structure_id','atom','direction']
# Set target atoms on eight-point protocols.
for mat,proto in [('CrI3','x64in'),('NiBr2','fp64')]:
 sub=data[(data.material==mat)&(data.protocol==proto)]
 for sid in sub.structure_id.unique():
  atoms={a for (m,p,s,a,d) in states if (m,p,s)==(mat,proto,sid)};assert len(atoms)==1;data.loc[sub.index[sub.structure_id==sid],'atom']=next(iter(atoms))
data['atom']=data.atom.astype(int)
data=data.merge(cv,on=keys,how='left',validate='many_to_one',suffixes=('','_coverage'));assert data.absolute_path_max.notna().all()
pairkeys=keys+['basis','seed'];short=data[data.stage=='short'][pairkeys+['R','S','DTR']].rename(columns={'R':'short_R','S':'short_S','DTR':'short_DTR'})
data=data.merge(short,on=pairkeys,how='left',validate='many_to_one');data['R_ratio']=data.R/data.short_R;data['S_ratio']=data.S/data.short_S;data['DTR_ratio']=data.DTR/data.short_DTR;data.to_csv(OUT/'coverage-directions.csv',index=False)
print('COVERAGE COMPLETE',len(data),flush=True)
# Quantization floor diagnostics: onsite equality by direction and residual-energy fraction.
part=csv(ROOT/'experiments/fp64-mechanism-20261009/partition-directions.csv');part=part[(part.material=='NiBr2')&(part.partition=='onsite')].copy()
noise=[]
for (sid,d),g in part.groupby(['structure_id','direction']):
 noise.append(dict(structure_id=sid,direction=d,DTR_min=g.DTR.min(),DTR_max=g.DTR.max(),relative_DTR_spread=(g.DTR.max()-g.DTR.min())/g.DTR.median()))
pd.DataFrame(noise).to_csv(OUT/'NiBr2-input-floor.csv',index=False)
pp=part.rename(columns={'R':'onsite_R','DTR':'onsite_DTR'});base=data[(data.material=='NiBr2')&(data.protocol=='fp64')].merge(pp[['run_id','structure_id','direction','onsite_R','onsite_DTR']],on=['run_id','structure_id','direction']);base['onsite_R_fraction']=base.onsite_R/base.R;base['onsite_R_energy_fraction']=(base.onsite_R/base.R)**2;base.to_csv(OUT/'NiBr2-floor-fractions.csv',index=False)
with (OUT/'coverage-stage.pkl').open('wb') as f:pickle.dump(dict(data=data,protected=protected,checks=checks,inventory=inventory,models=models,centers=centers,distributions=distributions,noise=noise,base=base),f)
# Structure-cluster bootstrap, exact weighted Spearman ranks (ties are reranked for
# every resample, including duplicated clusters). RNG is fixed independently per pair.
def rho(x,y):
 if np.ptp(x)<1e-14 or np.ptp(y)<1e-14:return np.nan
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean();return float(a@b/np.sqrt((a@a)*(b@b)))
def wranks(values,weights):
 order=np.argsort(values,kind='stable');s=values[order];starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1];counts=np.add.reduceat(weights[:,order],starts,axis=1);ranks=np.cumsum(counts,axis=1)-.5*counts+.5
 inv=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(s)]));result=np.empty_like(weights,dtype=float);result[:,order]=ranks[:,inv];return result
def wcorr(rx,ry,w):
 total=w.sum(1);mx=(w*rx).sum(1)/total;my=(w*ry).sum(1)/total;x=rx-mx[:,None];y=ry-my[:,None];num=(w*x*y).sum(1);den=np.sqrt((w*x*x).sum(1)*(w*y*y).sum(1));return np.divide(num,den,out=np.full(len(w),np.nan),where=den>1e-20)
def residualize(v,z,w=None):
 z=np.column_stack([np.ones(len(v)),z]);return v-z@np.linalg.lstsq(z,v,rcond=None)[0]
def partial(x,y,z):
 if np.ptp(x)<1e-14:return np.nan
 zz=np.column_stack([rankdata(z[:,j]) for j in range(z.shape[1])]);a=residualize(rankdata(x),zz);b=residualize(rankdata(y),zz)
 if np.std(a)<1e-10 or np.std(b)<1e-10:return np.nan
 return np.corrcoef(a,b)[0,1]
metrics=[f'{kind}_{suffix}' for kind in ['single','absolute','relative'] for suffix in ['path_max','path_mean','knn10_distance','knn30_distance','knn100_distance','k10_projection','k30_projection','k100_projection','k10_fraction','k30_fraction','k100_fraction']]
# Higher distances mean less coverage; projections/fractions mean more coverage.
correlations=[];groups=[];boot_store={};details=[]
for (mat,proto,basis,seed),g in data[data.stage=='long'].groupby(['material','protocol','basis','seed']):
 g=g.sort_values(['structure_id','atom','direction']);sids=sorted(g.structure_id.unique());codes=np.array([sids.index(s) for s in g.structure_id]);ns=len(sids);counts=np.random.default_rng(20261012).multinomial(ns,np.full(ns,1/ns),size=2000);weights=counts[:,codes].astype(float);targets=['R','R_ratio','short_R','DTR','DTR_ratio'];yv={t:g[t].to_numpy(float) for t in targets}
 ryboot={t:wranks(yv[t],weights) for t in targets} if ns>4 else {}
 rystruct={t:wranks(np.array([yv[t][codes==j].mean() for j in range(ns)]),counts) for t in targets} if ns>4 else {}
 # Reserve source hashes before potentially long statistical pass.
 print('CORRELATE',mat,proto,basis,seed,len(g),flush=True)
 partial_cache={}
 if ns>4:
  for kk in ['single','absolute','relative']:
   zz=g[['train_siblings',kk+'_structure_center']].to_numpy(float)
   rz=np.stack([wranks(zz[:,j],weights) for j in range(zz.shape[1])],axis=-1)
   design=np.concatenate([np.ones((*weights.shape,1)),rz],axis=-1)
   gram=np.einsum('bni,bn,bnj->bij',design,weights,design);pinv=np.linalg.pinv(gram,rcond=1e-12)
   eycache={}
   for tt in targets:
    ry=ryboot[tt];by=np.einsum('bij,bj->bi',pinv,np.einsum('bni,bn,bn->bi',design,weights,ry));eycache[tt]=ry-np.einsum('bni,bi->bn',design,by)
   partial_cache[kk]=(design,pinv,eycache)
 for metric in metrics:
  xv=g[metric].to_numpy(float);kind=metric.split('_')[0];z=g[['train_siblings',kind+'_structure_center']].to_numpy(float)
  within={t:np.array([rho(xv[codes==j],yv[t][codes==j]) for j in range(ns)]) for t in targets}
  xx=np.array([xv[codes==j].mean() for j in range(ns)]);yy={t:np.array([yv[t][codes==j].mean() for j in range(ns)]) for t in targets}
  # Eight-point sets are descriptive only: no confidence intervals/significance.
  if ns>4:
   rx=wranks(xv,weights);rxs=wranks(xx,counts)
   design,pinv,eycache=partial_cache[kind];bx=np.einsum('bij,bj->bi',pinv,np.einsum('bni,bn,bn->bi',design,weights,rx));ex=rx-np.einsum('bni,bi->bn',design,bx)
  for t in targets:
   for scope in ['all','within','structure','partial']:
    if scope=='all':point=rho(xv,yv[t])
    elif scope=='within':point=float(np.nanmedian(within[t])) if np.isfinite(within[t]).any() else np.nan
    elif scope=='structure':point=rho(xx,yy[t])
    else:point=partial(xv,yv[t],z)
    boots=np.full(2000,np.nan)
    if ns>4 and np.isfinite(point):
     if scope=='all':boots=wcorr(rx,ryboot[t],weights)
     elif scope=='structure':boots=wcorr(rxs,rystruct[t],counts)
     elif scope=='within':
      # Median of per-structure correlations; selected structures retain all directions.
      draw=np.array([np.repeat(within[t],c) for c in counts]);boots=np.nanmedian(draw,axis=1)
     else:
      # Rank partial correlation: project out sibling count and center distance in each weighted resample.
      boots=wcorr(ex,eycache[t],weights)
    finite=boots[np.isfinite(boots)];lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
    row=dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,target=t,scope=scope,rho=point,CI95_low=lo,CI95_high=hi,n_directions=len(g),n_structures=ns,n_bootstrap_valid=len(finite),note='只能看趋势；不做显著性/区间' if ns==4 else '2000 structure cluster bootstrap; RNG20261012')
    correlations.append(row);boot_store[mat,proto,basis,int(seed),metric,t,scope]=boots
   if t=='R_ratio':
    for j,s in enumerate(sids):details.append(dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,structure_id=s,within_rho=within[t][j]))
  # Quantile bins retain ties; no splitting identical distances by row order.
  bins=pd.qcut(g[metric],q=4,labels=False,duplicates='drop')
  for binid,h in g.groupby(bins):
   groups.append(dict(material=mat,protocol=proto,basis=basis,seed=int(seed),metric=metric,group=int(binid)+1,directions=len(h),structures=h.structure_id.nunique(),distance_min=h[metric].min(),distance_max=h[metric].max(),long_R_geomean=np.exp(np.log(h.R).mean()),R_ratio_geomean=np.exp(np.log(h.R_ratio).mean()),R_ratio_median=h.R_ratio.median(),short_R_geomean=np.exp(np.log(h.short_R).mean()),long_DTR_geomean=np.exp(np.log(h.DTR).mean())))
corr=pd.DataFrame(correlations);corr.to_csv(OUT/'correlation.csv',index=False);pd.DataFrame(details).to_csv(OUT/'within-structure-correlations.csv',index=False);grp=pd.DataFrame(groups);grp.to_csv(OUT/'groups.csv',index=False)
summaries=[]
for (mat,proto,metric,target,scope),g in corr.groupby(['material','protocol','metric','target','scope']):
 bs=np.stack([boot_store[mat,proto,r.basis,int(r.seed),metric,target,scope] for r in g.itertuples()]);valid=np.isfinite(bs).any(axis=0);bmed=np.nanmedian(bs[:,valid],axis=0) if valid.any() else np.array([]);lo,hi=np.quantile(bmed,[.025,.975]) if len(bmed) else [np.nan,np.nan]
 summaries.append(dict(material=mat,protocol=proto,metric=metric,target=target,scope=scope,median_rho=g.rho.median(),positive=int((g.rho>0).sum()),negative=int((g.rho<0).sum()),undefined=int(g.rho.isna().sum()),pairs=len(g),CI95_low=lo,CI95_high=hi))
summary=pd.DataFrame(summaries);summary.to_csv(OUT/'correlation-summary.csv',index=False)
# Paired response equality: DTR ratio / R ratio = 1 / S ratio up to epsilon.
rr=data[data.stage=='long'];response=rr.groupby(['material','protocol']).agg(S_ratio_min=('S_ratio','min'),S_ratio_median=('S_ratio','median'),S_ratio_max=('S_ratio','max')).reset_index();response['max_ratio_identity_relative_error']=[np.max(np.abs((h.DTR_ratio/h.R_ratio)*h.S_ratio-1)) for _,h in rr.groupby(['material','protocol'])];response.to_csv(OUT/'response-pair-check.csv',index=False)
# Protect all manifests/splits/inputs actually consumed; duplicated model inputs are
# validated separately for eight-point protocols (manifest may share the same archive).
for mat,proto in [('CrI3','x64in'),('NiBr2','fp64')]:
 folder='se-taylor-v1-fp64-x64in' if proto=='x64in' else 'se-taylor-v1-fp64'
 for run in data[(data.material==mat)&(data.protocol==proto)].model.unique():
  # Map common pair name back to source result directory.
  candidates=list((ROOT/f'results/{mat}/{folder}').glob('*/manifest.json'))
  model=next(m for m in models if m['model']==run);stage=model['stage'];basis=model['basis']
  mp=next(p for p in candidates if runbasis(p.parent.name)==basis and ('long' if p.parent.name.endswith('-long') else 'short')==stage)
  m=read(mp)
  for profile in ['zero','perturbations']:
   z,stateidx=profile_archive(m,profile,mat)
   with z:
    for i,r in enumerate(m['profiles'][profile]['records']):
     if profile=='zero' or r['direction'] in ['tangent_1','tangent_2']:assert digest(arr(z,stateidx[r['state_id']],'magmom'))==r['magmom_sha256']
checkpoint()
after={p:sha(p) for p in protected};unchanged=all(after[p]==h for p,h in protected.items());save('preservation-check.json',dict(status='complete',all_unchanged=unchanged,before=protected,after=after,checks=checks,protected_files=len(protected)));assert unchanged
print('DONE all sources unchanged',len(protected),flush=True)
