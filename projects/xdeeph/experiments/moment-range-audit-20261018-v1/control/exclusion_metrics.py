"""Reaggregate saved sufficient statistics only. No inference or band imports."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import ast,csv,hashlib,io,itertools,json,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];O=E/'supplementary/exclusion';O.mkdir(parents=True,exist_ok=True)
LK=R/'experiments/lkag-exchange-20261017-v1';OSC=R/'experiments/onsite-shift-correction-20261017-v1';FV=R/'experiments/frozen-vs-full-response-20261018-v1';MA=R/'experiments/mae-j-reference-audit-20261018-v1'
HASH={};OUT=[];details={};DROP={'129','4','171','264'}
def read(p):
 p=Path(p);b=p.read_bytes();h=hashlib.sha256(b).hexdigest();assert str(p) not in HASH or HASH[str(p)]==h,('input changed',p);HASH[str(p)]=h;return b
def js(p):return json.loads(read(p))
def csvrows(p):return list(csv.DictReader(io.StringIO(read(p).decode())))
def save(n,d):(O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ci(x):
 x=np.asarray(x);return np.quantile(x[np.isfinite(x)],[.025,.975]).tolist() if np.isfinite(x).any() else None

def record(ex,model,metric,old,new,oldci=None,newci=None,variant='',coefficient='',nold=None,nnew=None,note='',reproduced=None):
 if old is None or new is None:return
 old=float(old);new=float(new)
 if reproduced is not None:assert np.isclose(old,reproduced,atol=1e-6,rtol=1e-7),(ex,model,metric,variant,old,reproduced)
 width=float(oldci[1]-oldci[0]) if oldci is not None else None;delta=new-old
 OUT.append(dict(experiment=ex,model=model,variant=variant,coefficient=coefficient,metric=metric,n_original=nold,n_retained=nnew,original=old,after_exclusion=new,change=delta,abs_change=abs(delta),original_CI95_low=oldci[0] if oldci else None,original_CI95_high=oldci[1] if oldci else None,after_CI95_low=newci[0] if newci else None,after_CI95_high=newci[1] if newci else None,original_CI95_width=width,change_over_original_CI_width=abs(delta)/width if width and width>0 else None,exceeds_10percent_original_CI_width=bool(abs(delta)>.1*width) if width is not None and width>0 else None,note=note))
def getci(r,lo='ci95_low',hi='ci95_high'):return [float(r[lo]),float(r[hi])]
def funcs(p,names,ns):
 tree=ast.parse(read(p).decode());defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];exec(compile(ast.Module(body=defs,type_ignores=[]),str(p),'exec'),ns);return ns
reg=funcs(R/'control/robust-implied-exchange-20261010-v1/regression.py',{'regress'},dict(np=np,DELTA=1.345))['regress']
started=datetime.now(timezone(timedelta(hours=8))).isoformat();read(Path(__file__));read(R/'HANDOFF.md');read(E/'control/predeclared.md')
# LKAG: exactly the saved paired task statistics used by the old publisher.
ms=js(LK/'control/models.json');sel=js(LK/'control/selection.json');oldt=csvrows(LK/'lkag-J.csv');oldr=csvrows(LK/'lkag-ratios.csv');oldo=csvrows(LK/'lkag-oracle.csv')
for mi,m in enumerate(ms):
 mat=m['material'];ids=[s['id'] for s in sel[mat]['selected']];keep=np.array([not(mat=='NiBr2' and sid in DROP) for sid in ids]);arrays={}
 for variant in ['DFT','model','oracle']:
  a=[]
  for si,sid in enumerate(ids):
   root=LK/'noncollinear'/('pilot' if mi in [0,8] and si==0 else 'full')/m['id']/sid
   d=js(root/variant/'result.json');assert d['converged'];j=np.array(d['J_meV']);a.append([*j,j[0]+j[2]])
  arrays[variant]=np.array(a)
 draw=np.random.default_rng(20261017).integers(0,int(keep.sum()),(2000,int(keep.sum())));avg={v:a[keep].mean(0) for v,a in arrays.items()};bs={v:a[keep][draw].mean(1) for v,a in arrays.items()}
 for j,co in enumerate(['J1','J2','J3','J13']):
  if co=='J13' and mat=='CrI3':continue
  for variant in arrays:
   r=next(r for r in oldt if r['model']==m['id'] and r['variant']==variant and r['coefficient']==co)
   record('lkag-exchange',m['id'],'J_meV',r['J_meV'],avg[variant][j],getci(r,'ci95_low_meV','ci95_high_meV'),ci(bs[variant][:,j]),variant,co,4,int(keep.sum()),reproduced=arrays[variant][:,j].mean())
  for variant in ['model','oracle']:
   r=next(r for r in oldr if r['model']==m['id'] and r['variant']==variant and r['coefficient']==co)
   record('lkag-exchange',m['id'],'J_over_DFT',r['ratio'],avg[variant][j]/avg['DFT'][j],getci(r),ci(bs[variant][:,j]/bs['DFT'][:,j]),variant,co,4,int(keep.sum()),reproduced=arrays[variant][:,j].mean()/arrays['DFT'][:,j].mean())
  r=next(r for r in oldo if r['model']==m['id'] and r['coefficient']==co)
  fraction=1-abs(avg['oracle'][j]-avg['DFT'][j])/max(abs(avg['model'][j]-avg['DFT'][j]),1e-15);b=1-abs(bs['oracle'][:,j]-bs['DFT'][:,j])/np.maximum(abs(bs['model'][:,j]-bs['DFT'][:,j]),1e-15)
  record('lkag-exchange',m['id'],'oracle_error_removed',r['error_removed'],fraction,getci(r),ci(b),'oracle',co,4,int(keep.sum()))
print('LKAG done',flush=True)
# Onsite: reuse saved validation predictions; no refitting of correction models.
variants=['DFT','uncorrected','full','without_magnetic','without_bond','without_onsite','oracle'];old=csvrows(OSC/'corrected-J-ratios.csv');onsite_rows=[]
for m in js(OSC/'control/models.json'):
 model=m['id'];mat=m['material'];oldrows=[r for r in old if r['model']==model];files=sorted((OSC/'models'/model/'validation').glob('*.npz'));n=len(files)
 if mat=='CrI3':
  for r in oldrows:
   for metric,column in [('J_over_DFT','ratio'),('J','J'),('MAE_eV','MAE_eV'),('MAE_over_uncorrected','MAE_over_uncorrected'),('onsite_RMS_eV','onsite_gap_RMS_eV')]:record('onsite-shift-correction',model,metric,r[column],r[column],getci(r) if metric=='J_over_DFT' else None,getci(r) if metric=='J_over_DFT' else None,r['variant'],nold=n,nnew=n,note='CrI3无越界；原统计不变')
  continue
 data=[]
 for p in files:
  with np.load(io.BytesIO(read(p)),allow_pickle=False) as z:data.append({k:z[k].copy() for k in z.files})
 ids=np.array([str(d['structure']) for d in data]);mask=~np.isin(ids,list(DROP));x=np.stack([d['x'] for d in data]).reshape(n,-1);y=np.stack([d['energies'] for d in data]);mae=np.stack([d['mae'] for d in data]);gap=np.stack([d['onsite_gap'] for d in data]);coeff= -reg(x,y,huber=True)[0][0,0]/27
 xx,yy=x[mask],y[mask];beta=-reg(xx,yy,huber=True)[0][0,0]/27;draw=np.random.default_rng(20261017).integers(0,len(xx),(2000,len(xx)));samples=[]
 for batch in np.array_split(draw,80):samples.append(-reg(xx[batch],yy[batch],huber=True)[0][:,0,:]/27)
 samples=np.concatenate(samples);ratios=beta/beta[0];bratios=samples/samples[:,0,None]
 for j,variant in enumerate(variants):
  r=next(r for r in oldrows if r['variant']==variant);a=mae[mask,j].mean();rms=np.sqrt(np.mean(gap[mask,j]**2));ar=a/mae[mask,1].mean()
  for metric,column,v,rep,oc,nc in [('J_over_DFT','ratio',ratios[j],coeff[j]/coeff[0],getci(r),ci(bratios[:,j])),('J','J',beta[j],coeff[j],None,None),('MAE_eV','MAE_eV',a,mae[:,j].mean(),None,None),('MAE_over_uncorrected','MAE_over_uncorrected',ar,mae[:,j].mean()/mae[:,1].mean(),None,None),('onsite_RMS_eV','onsite_gap_RMS_eV',rms,np.sqrt(np.mean(gap[:,j]**2)),None,None)]:
   record('onsite-shift-correction',model,metric,r[column],v,oc,nc,variant,nold=n,nnew=int(mask.sum()),note='校正器和预测固定，仅validation删除129、4；无原CI的量不作10%判定',reproduced=rep)
  onsite_rows.append(dict(model=model,variant=variant,old_pass=r['meets_threshold'],after_pass=bool(ratios[j]>=.9 and ar<=1.05),J_over_DFT=float(ratios[j]),MAE_over_uncorrected=float(ar)))
 print('Onsite done',model,flush=True)
save('onsite-pass-checks.json',onsite_rows)
# Training CV tables have no excluded train members; retain their exact saved values.
for m in js(OSC/'control/models.json'):
 learning=js(OSC/'models'/m['id']/'learning/learning.json')
 for variant,categories in learning.items():
  for category,v in categories.items():
   record('onsite-shift-correction/training-CV',m['id'],'nested_CV_R2',v['nested_CV_R2'],v['nested_CV_R2'],variant=variant+'/'+category,note='训练构型无越界；不重新训练或选择算法')
for r in csvrows(MA/'simple-baselines.csv'):
 for column in ['constant_OOF_R2','full_nested_R2','ridge_nested_R2','krr_nested_R2','mlp_nested_R2']:
  record('mae-j-reference-audit/training-CV',r['model'],column,r[column],r[column],variant=r['category'],note='训练构型无越界；原CV表不变')

# MAE/J common-reference tables all use training IDs and remain exactly unchanged.
read(MA/'report.md');read(MA/'control/analyze.py');population=csvrows(MA/'common-reference-by-structure.csv');assert not {r['structure'] for r in population}&DROP
for r in csvrows(MA/'common-reference-summary.csv'):
 for column,cl,ch in [('common_J_fraction','fraction_CI95_low','fraction_CI95_high'),('baseline_ratio','baseline_CI95_low','baseline_CI95_high'),('projected_oracle_ratio','projected_CI95_low','projected_CI95_high'),('common_c_std',None,None),('Ni_scalar_std',None,None),('Ni_selective_std',None,None),('Br_scalar_std',None,None),('Br_selective_std',None,None)]:
  interval=getci(r,cl,ch) if cl else None;record('mae-j-reference-audit',r['model'],column,r[column],r[column],interval,interval,nold=300,nnew=300,note='直接主表原300训练构型无越界，严格不变')
for r in csvrows(MA/'common-reference-contributions.csv'):
 record('mae-j-reference-audit',r['model'],'common_reference_component_J',r['J'],r['J'],getci(r,'CI95_low','CI95_high'),getci(r,'CI95_low','CI95_high'),variant=r['component'],nold=300,nnew=300,note='直接归因主表不变')
for r in list(OUT):
 if r['experiment']=='onsite-shift-correction':OUT.append(dict(r,experiment='mae-j-reference-audit/reused-validation',note='该审计引用/核验的validation；数值变化复用本轮onsite剔除表'))
# Frozen/full local: pure fit definitions extracted without importing publishing/inference modules.
ns=funcs(FV/'control/fvf_aggregate.py',{'fit'},dict(np=np,itertools=itertools));fit=ns['fit'];models=js(FV/'control/models.json');selection=js(FV/'control/selection.json');olds={d['model']:d for d in js(FV/'local-summary.json')};localrows=csvrows(FV/'local-by-structure.csv');globalrows=csvrows(FV/'global-rotation.csv');incomplete=[]
def root_for(phase,model,sid):
 root=FV/phase/model/sid;p=root/'recovery.json';return Path(js(p)['result_root']) if p.exists() else root
for mi,m in enumerate(models):
 model=m['id'];mat=m['material'];old=olds[model];present={r['structure'] for r in localrows if r['model']==model}
 if not old.get('complete'):
  incomplete.append(dict(model=model,original_structures=old['structures'],reason='原主表未完成，没有可比较的主表点估计/CI；不把未完成样本冒充完整结果'));continue
 ids=[s['id'] for s in selection[mat]['selected'] if s['id'] in present];fs=[];refs=[];gs=[];maxg=[]
 for sid in ids:
  phase='pilot' if mi in [0,8] and sid in [s['id'] for s in selection[mat]['selected'][:2]] else 'full';root=root_for(phase,model,sid);d=js(root/'statistics.json');fs.append((fit(d['rows'],d['meta'],5),fit(d['rows'],d['meta'],10)))
  refs.append(next(q for q in d['rows'] if q['kind']=='pair' and q['angle']==20 and q['a']==0 and q['b']==0 and q['si']==1 and q['sj']==1))
  gr=[r for r in globalrows if r['model']==model and r['structure']==sid];gs.append(next(r for r in gr if int(r['angle'])==20 and int(r['sign'])==1));maxg.append(max(abs(float(r['full_meV'])) for r in gr))
 keep=np.array([not(mat=='NiBr2' and sid in DROP) for sid in ids]);draw=np.random.default_rng(20261018).integers(0,int(keep.sum()),(2000,int(keep.sum())))
 def means(v):
  v=np.asarray(v,float);return float(v[keep].mean()),ci(v[keep][draw].mean(1)),float(v.mean())
 def ratio(a,b):
  a,b=np.asarray(a,float),np.asarray(b,float);aa=a[keep];bb=b[keep];den=bb[draw].mean(1);return float(aa.mean()/bb.mean()),ci(np.divide(aa[draw].mean(1),den,out=np.full(len(den),np.nan),where=abs(den)>=.01)),float(a.mean()/b.mean())
 full=np.array([f['Keff_meV']['delta_full_meV'] for f,w in fs]);frozen=np.array([f['Keff_meV']['delta_frozen_meV'] for f,w in fs]);delta=full-frozen
 for metric,values,ckey in [('K_full_meV',full,'K_full_CI'),('K_frozen_meV',frozen,'K_frozen_CI'),('delta_K_meV',delta,'delta_K_CI')]:
  v,nc,rep=means(values);record('frozen-vs-full-response/local',model,metric,old[metric],v,old[ckey],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 for name,values,key in [('J_full_meV',-full/2,'K_full_CI'),('J_frozen_meV',-frozen/2,'K_frozen_CI'),('J_difference_meV',-delta/2,'delta_K_CI')]:
  v,nc,rep=means(values);oc=[-old[key][1]/2,-old[key][0]/2];ov=old.get(name,-old['delta_K_meV']/2);record('frozen-vs-full-response/local',model,name,ov,v,oc,nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 v,nc,rep=ratio(full,frozen);record('frozen-vs-full-response/local',model,'K_full_over_frozen',old['ratio'],v,old['ratio_CI'],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 v,nc,rep=ratio([w['Keff_meV']['delta_full_meV'] for f,w in fs],[w['Keff_meV']['delta_frozen_meV'] for f,w in fs]);record('frozen-vs-full-response/local',model,'ratio_10_20',old['ratio_10_20'],v,nold=4,nnew=int(keep.sum()),reproduced=rep)
 contrib={name:np.array([f['Keff_meV'].get(name,0.) for f,w in fs]) for name in fs[0][0]['Keff_meV'] if not name.startswith('delta_')};total=sum(contrib.values());v,nc,rep=ratio(total,delta);record('frozen-vs-full-response/local',model,'first_order_closure',old['first_order_closure'],v,old['closure_CI'],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 er=np.array([r['relax_meV'] for r in refs]);v,nc,rep=means(er);record('frozen-vs-full-response/local',model,'relax_20_meV',old['delta_E_relax_20_meV'],v,old['delta_E_relax_20_CI'],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 ec={}
 for name in sorted({k for r in refs for k in r['blocks_meV']}):
  key='/'.join(name.split('/')[:2]);ec[key]=ec.get(key,0)+np.array([r['blocks_meV'].get(name,0.) for r in refs])
 v,nc,rep=ratio(sum(ec.values()),er);record('frozen-vs-full-response/local',model,'energy_closure',old['energy_closure'],v,old['energy_closure_CI'],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 for name,values in ec.items():
  v,nc,rep=ratio(values,er);r=old['energy_blocks'][name];record('frozen-vs-full-response/local',model,'energy_block_share',r['share'],v,r['share_CI'],nc,variant=name,nold=4,nnew=int(keep.sum()),reproduced=rep)
 for key,col in [('delta_full_meV','full_meV'),('delta_frozen_meV','frozen_meV'),('relax_meV','relax_meV')]:
  v,nc,rep=means([float(g[col]) for g in gs]);r=old['global_20'][key];record('frozen-vs-full-response/global',model,key,r['mean'],v,r['CI'],nc,nold=4,nnew=int(keep.sum()),reproduced=rep)
 for source in ['full','frozen']:
  key='raw_'+source+'_RMSE_mean_meV';v,nc,rep=means([f['raw_pair_fit'][source]['RMSE_meV'] for f,w in fs]);record('frozen-vs-full-response/local',model,key,old[key],v,nold=4,nnew=int(keep.sum()),reproduced=rep)
 record('frozen-vs-full-response/global',model,'max_abs_full_meV',old['global_full_max_abs_meV'],max(np.asarray(maxg)[keep]),nold=4,nnew=int(keep.sum()),reproduced=max(maxg))
print('Frozen local done',flush=True);save('original-incomplete-local.json',incomplete)
# Pair regressions: complete saved stages only, shared endpoints resampled by configuration.
def ols(x,y,w=None):
 w=np.ones(len(x)) if w is None else np.asarray(w,float)
 if (w>0).sum()<3:return None
 xc=x-np.average(x,weights=w);yc=y-np.average(y,weights=w);den=np.sum(w*xc**2);sst=np.sum(w*yc**2)
 if den<=1e-24 or sst<=1e-24:return None
 slope=np.sum(w*xc*yc)/den;return dict(slope=float(slope),R2=float(1-np.sum(w*(yc-slope*xc)**2)/sst))
def pairfit(rs,kind):
 x=np.array([float(r['DFT_relax_meV'])+(float(r['DFT_frozen_meV']) if kind=='net' else 0) for r in rs]);y=np.array([float(r['model_relax_meV'])+(float(r['model_frozen_meV']) if kind=='net' else 0) for r in rs]);names=sorted({r[k] for r in rs for k in ['id1','id2']});lookup={s:i for i,s in enumerate(names)};a,b=[np.array([lookup[r[k]] for r in rs]) for k in ['id1','id2']];rng=np.random.default_rng(20261018);bs=[]
 for _ in range(2000):
  counts=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names));v=ols(x,y,counts[a]*counts[b])
  if v:bs.append(v)
 return ols(x,y),{k:ci([r[k] for r in bs]) for k in ['slope','R2']}
# The original read-only follower periodically rewrites the timestamp. Freeze a local input snapshot.
net_source=FV/'supplementary/followup-v3/results.json';net_raw=net_source.read_bytes();net_snapshot=O/'net-source-snapshot.json';net_snapshot.write_bytes(net_raw)
net=js(net_snapshot)['net_pair_diagnostics'];net_selected={r['name']:r for r in net if r['name'].startswith('NiBr2')}

for path in sorted((FV/'supplementary').glob('*-500-pairs.csv')):
 model=path.name[:-len('-500-pairs.csv')];rs=csvrows(path);mat='NiBr2' if model.startswith('NiBr2') else 'CrI3';remain=[r for r in rs if mat!='NiBr2' or not ({r['id1'],r['id2']}&DROP)]
 if len(rs)!=500:continue
 original=js(path.with_name(model+'-500-summary.json'))
 for kind in ['relax','net']:
  ov,oci=(original['regression'],original['configuration_bootstrap_CI95']) if kind=='relax' else (next(r for r in net if r['name']==model+'-500')['full']['regression'],next(r for r in net if r['name']==model+'-500')['full']['configuration_CI95'])
  nv,nci=pairfit(remain,kind)
  x=np.array([float(r['DFT_relax_meV'])+(float(r['DFT_frozen_meV']) if kind=='net' else 0) for r in rs]);y=np.array([float(r['model_relax_meV'])+(float(r['model_frozen_meV']) if kind=='net' else 0) for r in rs]);rep=ols(x,y)
  for k in ['slope','R2']:record('frozen-vs-full-response/pairs-500',model,kind+'_'+k,ov[k],nv[k],oci[k],nci[k],nold=500,nnew=len(remain),note='任一端越界的对均删除；按构型bootstrap，端点重复数乘积权重',reproduced=rep[k])
  if kind=='relax':
   # Original main table also quoted pair bootstrap; same point change, distinct original width.
   for k in ['slope','R2']:record('frozen-vs-full-response/pairs-500/original-pair-CI',model,kind+'_'+k,ov[k],nv[k],original['pair_bootstrap_CI95'][k],nci[k],nold=500,nnew=len(remain),note='对照原按对区间；新CI仍按构型')
 # Median absolute relax/frozen ratios from the prior supplementary main table.
 wm=funcs(FV/'control/supplementary_analysis.py',{'weighted_median'},dict(np=np))['weighted_median']
 names=sorted({r[k] for r in remain for k in ['id1','id2']});look={v:i for i,v in enumerate(names)};a,b=[np.array([look[r[k]] for r in remain]) for k in ['id1','id2']]
 rng=np.random.default_rng(20261018);samples={'DFT':[],'model':[]};v={source:np.array([float(r[source+'_ratio']) for r in remain]) for source in samples}
 for _ in range(2000):
  cnt=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names));w=cnt[a]*cnt[b]
  for source in samples:
   value=wm(v[source],w)
   if value is not None:samples[source].append(value)
 for source in samples:
  r=original['ratio'][source];record('frozen-vs-full-response/pairs-500',model,'abs_relax_over_frozen_median',r['median'],np.median(v[source]),r['median_configuration_bootstrap_CI95'],ci(samples[source]),variant=source,nold=500,nnew=len(remain),note='比值中位数的按构型CI；不是逐对分布范围',reproduced=np.median([float(q[source+'_ratio']) for q in rs]))
 details[model]=dict(original_pairs=len(rs),retained_pairs=len(remain),removed_pairs=[dict(id1=r['id1'],id2=r['id2']) for r in rs if r not in remain])
 print('Pairs done',model,flush=True)
save('removed-pairs.json',details)
with (O/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(OUT[0]));w.writeheader();w.writerows(OUT)
save('metrics.json',OUT)
net_end=net_source.read_bytes();net_live={r['name']:r for r in json.loads(net_end)['net_pair_diagnostics'] if r['name'] in net_selected};assert net_live==net_selected,'Scientific net inputs changed'
save('live-source-snapshot-check.json',dict(source=str(net_source),snapshot=str(net_snapshot),source_sha256_at_capture=hashlib.sha256(net_raw).hexdigest(),source_sha256_at_end=hashlib.sha256(net_end).hexdigest(),used_NiBr2_diagnostics_identical=True,note='Original follower may update the timestamp; numerical inputs copied to an immutable local snapshot and checked unchanged.'))
save('sha256-start.json',dict(started_at=started,files=HASH));after={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in HASH};changed=[p for p in HASH if HASH[p]!=after[p]];save('sha256-end.json',dict(all_unchanged=not changed,changed=changed,files=after));assert not changed,changed
save('completion.json',dict(done=True,metrics=len(OUT),input_hashes_unchanged=True,inference=False,diagonalization=False,training=False,new_DFT=False,bootstrap_replicates=2000,read_only_reaggregation=True,original_incomplete_local=incomplete))
print('DONE',len(OUT),flush=True)
