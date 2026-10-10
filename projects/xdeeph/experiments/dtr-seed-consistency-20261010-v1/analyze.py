"""CPU-only, read-only analysis. All writes stay beside this script.
Usage: python -B analyze.py --directions PATH --material CrI3 [--include-followup]
Followup accepts only complete best short/long panels (never epoch trajectories).
"""
import os
for k,v in {'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}.items(): os.environ[k]=v
import argparse, csv, json, hashlib, re, zipfile, io
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'deps'))
from itertools import combinations,product
from collections import deque
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path('/share/lws/projects/xdeeph'); OUT=Path(__file__).resolve().parent
LOCAL=ROOT/'experiments/dtr-locality-20261010-v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
 return h.hexdigest()
class Preservation:
 def __init__(self): self.before={}
 def protect(self,p):
  p=Path(p).resolve()
  if str(p) not in self.before:
   self.before[str(p)]=sha(p); self.save(False)
  return p
 def save(self,end):
  after={p:sha(p) for p in self.before} if end else {}
  changed=[p for p in after if after[p]!=self.before[p]]
  (OUT/'preservation-check.json').write_text(json.dumps(dict(status='complete' if end else 'before',before=self.before,after=after,changed=changed,all_unchanged=not changed if end else None),indent=2)+'\n')
  assert not changed,changed
 def readjson(self,p): return json.loads(self.protect(p).read_text())
 def frame(self,p): return pd.read_csv(self.protect(p),dtype={'structure_id':str,'layer':str})
P=Preservation()
def write(name,rows):
 pd.DataFrame(rows).to_csv(OUT/name,index=False)
def corr(x,y):
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean()
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(a@b/den) if den else np.nan

def task1(frame,mat,B):
 f=frame[frame.model.str.startswith(mat+'-')].copy()
 pat=r'^'+re.escape(mat)+r'-([GB]\d+)-(short|long)(?:-seed(\d+))?$'
 parsed=f.model.str.extract(pat); assert parsed[0].notna().all(),'Non-best models supplied'
 f['basis']=parsed[0];f['budget']=parsed[1];f['seed']=f.seed.astype(int)
 assert ((parsed[2].isna())|(parsed[2].astype('Int64')==f.seed)).all()
 key=['structure_id','atom','azimuth_deg'];panels={};inventory=[];ref=None
 for model,g in f.groupby('model',sort=True):
  assert not g.duplicated(key).any(),model
  g=g.sort_values(key);keys=list(g[key].itertuples(index=False,name=None))
  if ref is None: ref=keys
  assert keys==ref,(model,'direction keys differ')
  assert np.isfinite(g[['residual_norm','response_norm']].to_numpy()).all()
  assert (g[['residual_norm','response_norm']]>0).all().all()
  a=g.iloc[0];panels[a.basis,a.budget,int(a.seed)]=g
  inventory.append(dict(material=mat,model=model,basis=a.basis,budget=a.budget,seed=int(a.seed),directions=len(g),structures=g.structure_id.nunique(),directions_per_structure=';'.join(map(str,sorted(g.groupby('structure_id').size().unique()))),keys_identical=True))
 structures=sorted(f.structure_id.unique());idx=[np.flatnonzero(np.array([k[0] for k in ref])==s) for s in structures]
 rng=np.random.default_rng(20261010);draw=rng.integers(0,len(idx),(B,len(idx)));resampled=[np.concatenate([idx[j] for j in d]) for d in draw]
 rows=[];within=[];icc=[];reg=[];rs=[]
 def add(kind,basis,budget,seed_a,seed_b,x,y,refit=None):
  v=np.array([corr(x[i],y[i]) for i in idx]);boot=[];bootwithin=[]
  for d,ii in zip(draw,resampled):
   xx,yy=(refit(ii) if refit else (x[ii],y[ii]));boot.append(corr(xx,yy))
   if refit:
    bounds=np.cumsum([0]+[len(idx[j]) for j in d]);bootwithin.append(np.nanmedian([corr(xx[l:r],yy[l:r]) for l,r in zip(bounds[:-1],bounds[1:])]))
   else:bootwithin.append(np.nanmedian(v[d]))
  for scope,val,bb in [('pooled',corr(x,y),boot),('within_structure_median',np.nanmedian(v),bootwithin)]:
   lo,hi=np.nanquantile(bb,[.025,.975]);rows.append(dict(material=mat,kind=kind,basis=basis,budget=budget,seed_a=seed_a,seed_b=seed_b,scope=scope,spearman=val,ci95_low=lo,ci95_high=hi,structures=len(idx),directions=len(x),bootstrap=B))
  for s,val in zip(structures,v):within.append(dict(material=mat,kind=kind,basis=basis,budget=budget,seed_a=seed_a,seed_b=seed_b,structure_id=s,spearman=val))
 def decomp(y):
  n,k=y.shape;mu=y.mean();da=y.mean(1)-mu;sa=y.mean(0)-mu;e=y-mu-da[:,None]-sa
  sd=k*np.sum(da**2);ss=n*np.sum(sa**2);se=np.sum(e**2);total=sd+ss+se
  msd=sd/(n-1);mss=ss/(k-1);mse=se/((n-1)*(k-1));vd=(msd-mse)/k;vs=(mss-mse)/n
  return np.array([sd/total,ss/total,se/total,vd/(vd+vs+mse)])
 def residual(short,long):
  x=np.log(short);y=np.log(long);coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
  return y-coef[0]-coef[1]*x,coef
 bases=sorted(f.basis.unique())
 for basis in bases:
  for budget in ['short','long']:
   seeds=sorted(s for b,t,s in panels if (b,t)==(basis,budget))
   if len(seeds)<2:continue
   for a,b in combinations(seeds,2):
    for field,kind in [('residual_norm','R_cross_seed'),('response_norm','S_cross_seed')]: add(kind,basis,budget,a,b,panels[basis,budget,a][field].to_numpy(),panels[basis,budget,b][field].to_numpy())
   y=np.column_stack([np.log(panels[basis,budget,s].residual_norm.to_numpy()) for s in seeds]);point=decomp(y);bb=np.array([decomp(y[ii]) for ii in resampled]);lo,hi=np.quantile(bb,[.025,.975],axis=0)
   for j,name in enumerate(['direction_ss_fraction','seed_ss_fraction','seed_specific_ss_fraction','icc_two_way_absolute_single']):icc.append(dict(material=mat,basis=basis,budget=budget,seeds=';'.join(map(str,seeds)),statistic=name,value=point[j],ci95_low=lo[j],ci95_high=hi[j]))
  paired=sorted(s for b,t,s in panels if b==basis and t=='short' and (b,'long',s) in panels);rr={};raw={}
  for s in paired:
   x=panels[basis,'short',s].residual_norm.to_numpy();y=panels[basis,'long',s].residual_norm.to_numpy();add('R_short_long',basis,'short_vs_long',s,s,x,y)
   rr[s],c=residual(x,y);raw[s]=(x,y);reg.append(dict(material=mat,basis=basis,seed=s,intercept=c[0],log_short_slope=c[1],log_long_R2=1-np.var(rr[s])/np.var(np.log(y))))
  for a,b in combinations(paired,2):
   def refit(ii,a=a,b=b):return residual(raw[a][0][ii],raw[a][1][ii])[0],residual(raw[b][0][ii],raw[b][1][ii])[0]
   add('R_long_unpredicted_cross_seed',basis,'long_given_short',a,b,rr[a],rr[b],refit)
 for (basis,budget,s),g in panels.items():add('R_vs_S',basis,budget,s,s,g.residual_norm.to_numpy(),g.response_norm.to_numpy())
 for a,b in combinations(bases,2):
  for budget in ['short','long']:
   for s in sorted(set(k[2] for k in panels)):
    if (a,budget,s) in panels and (b,budget,s) in panels:add('R_cross_basis',a+'_vs_'+b,budget,s,s,panels[a,budget,s].residual_norm.to_numpy(),panels[b,budget,s].residual_norm.to_numpy())
 for name,rr in [('correlations',rows),('within-structure',within),('variance',icc),('regressions',reg),('inventory',inventory)]:write(f'{mat}-{name}.csv',rr)
 print('TASK1',mat,len(inventory),'models',len(ref),'aligned directions',flush=True)

def geometry(manifest,sid,defs):
 m=P.readjson(manifest);gp=P.protect(m['combined_graph']);i=next(i for i,r in enumerate(m['combined_records']) if str(r['source_id'])==sid and (r.get('profile')=='zero' or r.get('kind')=='zero'))
 target=next(s['target_magnetic_atom'] for s in m['structures'] if str(s['structure_id'])==sid)
 with zipfile.ZipFile(gp) as z:
  ei,ea,ek,sm,mask,pos,lat=[np.load(io.BytesIO(z.read(f'{i}:{f}.npy')),allow_pickle=False) for f in ['edge_index','edge_attr','edge_key','shape_mask','mask','pos','lattice']]
 keys=[tuple(map(int,k)) for k in ek];known=set(keys);reverse=[(-k[0],-k[1],-k[2],k[4],k[3]) for k in keys];assert all(k in known for k in reverse)
 canonical=np.array([k<=r for k,r in zip(keys,reverse)]);onsite=canonical&(ei[0]==ei[1])&(np.abs(ea[:,0])<=1e-5);hop=canonical&~onsite
 dist=np.full(len(pos),np.inf);dist[target]=0;adj=[set() for _ in pos]
 for u,v in ei.T:adj[u].add(v);adj[v].add(u)
 q=deque([target])
 while q:
  u=q.popleft()
  for v in adj[u]:
   if np.isinf(dist[v]):dist[v]=dist[u]+1;q.append(v)
 hops=np.minimum(dist[ei[0]],dist[ei[1]]);lat=lat.reshape(3,3)
 def mic(delta):
  frac=delta@np.linalg.inv(lat);nearest=np.rint(frac);bound=max(np.linalg.norm((frac-nearest)@lat,axis=1))/np.linalg.svd(lat,compute_uv=False)[-1];extent=int(np.ceil(bound+.5));offset=np.array(list(product(range(-extent,extent+1),repeat=3)));v=(frac[:,None,:]-nearest[:,None,:]-offset[None,:,:])@lat
  return np.sqrt(np.min(np.sum(v*v,axis=2),axis=1))
 real=np.minimum(mic(pos[ei[0]]-pos[target]),mic(pos[ei[1]]+ek[:,:3]@lat-pos[target]));bins=np.searchsorted(defs['real_boundaries_A'],real,side='right');elements=(sm&mask).sum(1)
 result={}
 for scheme,b in [('hop',np.minimum(hops,4).astype(int)),('real',bins)]:
  for layer in (defs['hop_nonempty_bins'] if scheme=='hop' else range(len(defs['real_boundaries_A'])+1)):
   selected=hop&(b==layer);result[scheme,str(layer) if layer<4 or scheme=='real' else '>=4']=(int(selected.sum()),int(elements[selected].sum()))
  assert sum(v[0] for (sc,l),v in result.items() if sc==scheme)==hop.sum()
 return result,str(gp)

def task2():
 defs=P.readjson(LOCAL/'layer-definitions.json');models=P.frame(LOCAL/'layers-models.csv');pairs=P.frame(LOCAL/'layers-pairs.csv');detail=P.frame(LOCAL/'layers-directions.csv');inv=P.frame(LOCAL/'data-inventory.csv')
 detail=detail[detail.dataset.isin(['audit','scaling4'])].copy();geo={};edge_rows=[];closure=[];model_rows=[]
 for (dataset,mat,run,sid),g in detail.groupby(['dataset','material','run_id','structure_id']):
  mp=inv[(inv.dataset==dataset)&(inv.material==mat)&(inv.run_id==run)&(inv.structure_id==sid)].manifest.unique();assert len(mp)==1
  gg,graph=geometry(mp[0],sid,defs[mat]);geo[dataset,mat,run,sid]=gg
  for (scheme,layer),(edges,elements) in gg.items():edge_rows.append(dict(dataset=dataset,material=mat,run_id=run,structure_id=sid,distance=scheme,layer=layer,hopping_edges=edges,effective_elements=elements,input_graph=graph,manifest=mp[0]))
  for (dr,scheme),ggg in g.groupby(['direction','distance']):
   hopg=ggg[ggg.layer!='onsite'];on=ggg[ggg.layer=='onsite'].iloc[0];expected=on.full_R_squared-on.R_squared;actual=hopg.R_squared.sum();err=abs(actual-expected)/max(abs(expected),1e-300)
   serr=abs((hopg.S**2).sum()-(on.full_S**2-on.S**2))/max(abs(on.full_S**2-on.S**2),1e-300)
   closure.append(dict(dataset=dataset,material=mat,run_id=run,structure_id=sid,direction=dr,distance=scheme,R_squared_relative_error=err,S_squared_relative_error=serr))
   assert err<1e-8 and serr<1e-8
   for r in hopg.itertuples():assert int(r.elements)==gg[r.distance,r.layer][1],(run,sid,r.layer,'elements differ')
 for (dataset,mat,run,scheme),g in detail[detail.layer!='onsite'].groupby(['dataset','material','run_id','distance']):
  sums=g.groupby('layer').agg(mean_R_squared=('R_squared','mean'),mean_S_squared=('S',lambda a:np.mean(a.to_numpy()**2)),mean_elements=('elements','mean'));edge={}
  for layer in sums.index:edge[layer]=np.mean([geo[dataset,mat,run,sid].get((scheme,layer),(0,0))[0] for sid in g.structure_id.unique()])
  for layer,r in sums.iterrows():
   old=models[(models.dataset==dataset)&(models.material==mat)&(models.run_id==run)&(models.distance==scheme)&(models.layer==layer)].iloc[0]
   assert np.isclose(old.R_squared,r.mean_R_squared,rtol=1e-10,atol=0)
   es=r.mean_elements/sums.mean_elements.sum();ss=r.mean_S_squared/sums.mean_S_squared.sum();rs=r.mean_R_squared/sums.mean_R_squared.sum()
   model_rows.append(dict(dataset=dataset,material=mat,run_id=run,budget='long' if run.endswith('-long') else 'short',distance=scheme,layer=layer,structures=g.structure_id.nunique(),directions=len(g[g.layer==layer]),mean_hopping_edges=edge[layer],edge_share=edge[layer]/sum(edge.values()),mean_effective_elements=r.mean_elements,elements_share=es,mean_S_squared=r.mean_S_squared,response_energy_share=ss,mean_R_squared=r.mean_R_squared,residual_energy_share=rs,R_enrichment_elements=rs/es,R_enrichment_response=rs/ss))
 mf=pd.DataFrame(model_rows);pair_rows=[]
 for (ds,mat,run,scheme),a in mf[mf.budget=='short'].groupby(['dataset','material','run_id','distance']):
  b=mf[(mf.dataset==ds)&(mf.material==mat)&(mf.run_id==run+'-long')&(mf.distance==scheme)]
  if b.empty:continue
  a=a.set_index('layer');b=b.set_index('layer');assert set(a.index)==set(b.index)
  delta=b.mean_R_squared-a.mean_R_squared;total=delta.sum();shares=delta/total
  valid=total>0 and (shares>=0).all() and (shares<=1).all();reason='' if valid else 'nonpositive_total_or_negative_or_over100pct_layer'
  for layer in a.index:
   x=a.loc[layer];y=b.loc[layer];d=shares[layer]
   original=pairs[(pairs.dataset==ds)&(pairs.material==mat)&(pairs.pair==run)&(pairs.distance==scheme)&(pairs.layer==layer)].iloc[0];assert np.isclose(original.delta_R_squared,delta[layer],rtol=1e-8,atol=1e-25)
   pair_rows.append(dict(dataset=ds,material=mat,pair=run,distance=scheme,layer=layer,edge_share=x.edge_share,elements_share_short=x.elements_share,elements_share_long=y.elements_share,response_energy_share_short=x.response_energy_share,response_energy_share_long=y.response_energy_share,R_squared_share_short=x.residual_energy_share,R_squared_share_long=y.residual_energy_share,delta_R_squared=delta[layer],hopping_delta_R_squared=total,delta_R_squared_share=d,short_enrichment_elements=x.R_enrichment_elements,long_enrichment_elements=y.R_enrichment_elements,delta_enrichment_elements=d/y.elements_share,short_enrichment_response=x.R_enrichment_response,long_enrichment_response=y.R_enrichment_response,delta_enrichment_response=d/y.response_energy_share,increment_valid_for_interpretation=valid,invalid_reason=reason))
 write('locality-edge-counts.csv',edge_rows);write('locality-models.csv',model_rows);write('locality-pairs.csv',pair_rows);write('locality-conservation.csv',closure)
 print('TASK2',len(model_rows),'model layers',len(pair_rows),'pair layers','max closure',max(r['R_squared_relative_error'] for r in closure),flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directions',type=Path,required=True);ap.add_argument('--material',required=True);ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--include-followup',action='store_true');ap.add_argument('--locality',action='store_true');args=ap.parse_args()
 for p in [ROOT/'AGENTS.md',ROOT/'HANDOFF.md',ROOT/'results/summaries/se-taylor-wide-v1/protocol.json',ROOT/'experiments/basis-seeds-followup-20261010-v1/PLAN.md']:P.protect(p)
 frame=P.frame(args.directions);task1(frame,args.material,args.bootstrap)
 if args.include_followup:
  base=ROOT/'results/summaries/basis-seeds-followup-20261010-v1';plan=P.readjson(base/'models-plan.json');pro=P.readjson(base/'NiBr2/protocol.json');tasks=P.readjson(base/'NiBr2/tasks.json');rows=[];discovery=[]
  assert pro['precision']=='N3 fp64 bs=1 float64 magnetic inputs'
  for mat in ['CrI3','NiBr2']:
   for directory in sorted((base/mat/'jobs').glob('*')):
    if not re.fullmatch(re.escape(mat)+r'-[GB]\d+-(?:short|long)(?:-seed\d+)?',directory.name):continue
    fs=sorted(directory.glob('*/direction-residuals.csv'));discovery.append(dict(material=mat,model=directory.name,structure_csvs=len(fs),included=len(fs)==20))
    if len(fs)!=20:continue
    for f in fs:
     completion=P.readjson(f.parent/'completion.json');assert completion['done'] and completion['directions']==(36 if mat=='NiBr2' else 32)
     assert completion['runtime']['environment']['JAX_ENABLE_X64']=='1'
     rows.append(P.frame(f))
  write('followup-availability.csv',discovery)
  if rows:
   extra=pd.concat(rows,ignore_index=True)
   for mat in sorted(extra.model.str.split('-').str[0].unique()):
    combined=pd.concat([frame[frame.model.str.startswith(mat+'-')],extra[extra.model.str.startswith(mat+'-')]],ignore_index=True)
    assert not combined.duplicated(['model','structure_id','atom','azimuth_deg']).any()
    task1(combined,mat,args.bootstrap)
 if args.locality:task2()
 P.save(True)
 print('PRESERVATION',len(P.before),'files unchanged',flush=True)
if __name__=='__main__':main()
