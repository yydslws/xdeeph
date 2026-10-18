from ref_tasklib import *
import csv,shutil
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
P=Protect('analysis-sha256');P.add(R/'HANDOFF.md')
def csvout(name,rows):
 with (E/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(a):return np.quantile(a,[.025,.975],axis=0)
def boot(fn):return np.concatenate([fn(q) for q in np.array_split(draws,80)])
def ridge_cv(X,y,groups,alpha):
 pred=np.empty(len(y))
 for tr,va in GroupKFold(5).split(X,y,groups):
  est=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),Ridge(alpha=alpha)),transformer=StandardScaler());est.fit(X[tr],y[tr]);pred[va]=est.predict(X[va])
 return float(r2_score(y,pred)),pred

ref=P.arr(M/'reference.npz');x=ref['X'];ids=ref['structures'].astype(str);draws=np.load(P.add(NI/'bootstrap-structure-indices.npy'))
ev=np.load(P.add(M/'DFT-training-occupied-eigenvalues.npy'));dft=ev[:,:,108:288].sum(2).mean(1);dft_band=ev[:,:,:108].mean((1,2))
models=[m for m in P.js(NI/'models.json') if m['stage']=='long'];oldsummary=list(csv.DictReader(P.add(R/'experiments/mae-j-reference-audit-20261018-v1/common-reference-summary.csv').open()))
summary=[];resrows=[];csrows=[];cvrows=[];judgments=[];drift=[];dftraw=None;validation=[];supplement=[]
for model in models:
 name=model['id'];p=NI/'retry2/models'/name;z=P.arr(p/'statistics.npz');g=P.js(p/'global-gauge.json');v2=P.arr(V/'models'/name/'binned-statistics.npz')
 assert np.array_equal(z['structures'].astype(str),ids);assert np.max(abs(z['total']-v2['total_first_order']))<1e-8
 refs=E/'full'/name/'references.npz';c=z['global_c_per_structure'][:,None];methods=['full']
 if refs.exists():
  a=P.arr(refs);assert np.array_equal(a['structures'].astype(str),ids);assert np.max(abs(a['c'][:,0]-c[:,0]))<1e-10;c=a['c'];methods=list(a['methods'].astype(str))
  if dftraw is None:dftraw=a['dft_Br_s']
  else:assert np.max(abs(dftraw-a['dft_Br_s']))<1e-10
 # A saved deep-band alternative is available for seed44 even though (a)/(b) are absent.
 if not refs.exists():
  saved=M/'models'/name/'per-structure.npz'
  if saved.exists():
   a=P.arr(saved);assert np.array_equal(a['structures'].astype(str),ids)
   assert np.max(abs(a['energies'][:,2]-v2['window_energies'][:,2]))<1e-8
   cb=a['energies'][:,:2].sum(1)/108-dft_band;c=np.c_[c,cb];methods.append('deep_bands_1_108')
 # Read compact Ni d onsite blocks only, for selective residual and response.
 ni=[];response=[]
 for sid in ids:
  a=P.arr(p/'onsite'/f'{sid}.npz');ov=a['Ni_Sdd'];n=ov.shape[-1];h0=(a['Ni_model'][:,:n,:n]-a['Ni_DFT'][:,:n,:n]+a['Ni_model'][:,n:,n:]-a['Ni_DFT'][:,n:,n:])/2
  ni.append(np.real(np.sum(ov.conj()*h0,axis=(1,2)))/np.sum(abs(ov)**2,axis=(1,2)))
  spin=np.zeros_like(a['Ni_model']);spin[:,:n,:n]=ov;spin[:,n:,n:]=ov;response.append(np.real(np.sum(a['Ni_sensitivity']*spin,axis=(1,2))))
 ni=np.array(ni);response=np.array(response);assert np.max(abs(ni-g['c']-z['a']))<1e-10
 center=c-g['c'];common=180*center;nires=np.sum((ni[:,:,None]-c[:,None,:])*response[:,:,None],axis=1)
 bins=np.c_[z['total'],common,nires];parts=common_fit(x,z['total'],bins)[0];bs=boot(lambda q:common_fit(x[q],z['total'][q],bins[q]))
 yy=np.c_[dft,z['energies'][:,0],z['energies'][:,0,None]-common];jj=jfit(x,yy)[0];jbs=boot(lambda q:jfit(x[q],yy[q]));baseline=jj[1]/jj[0]
 train=P.arr(OSC/'models'/name/'train.npz');learn=P.js(OSC/'models'/name/'learning/learning.json');mask=train['categories'].astype(str)=='Ni_d';X=train['X'][mask];y=train['y'][mask];groups=train['groups'][mask].astype(str)
 alpha=learn['full']['Ni_d']['train_only_search']['ridge']['parameters']['regressor__model__alpha'];idx=np.array([list(ids).index(s) for s in groups]);assert np.max(abs(y+ni[idx,np.tile(np.arange(9),300)]))<1e-10
 rawr2,rawpred=ridge_cv(X,y,groups,alpha)
 for k,method in enumerate(methods):
  fraction=parts[1+k]/parts[0];flo,fhi=ci(bs[:,1+k]/bs[:,0]);ratio=jj[2+k]/jj[0];rlo,rhi=ci(jbs[:,2+k]/jbs[:,0]);slope=np.polyfit(c[:,0],c[:,k],1)[0];corr=np.corrcoef(c[:,0],c[:,k])[0,1]
  row=dict(model=name,method=method,status='available',fraction=float(fraction),fraction_low=float(flo),fraction_high=float(fhi),J_DFT=float(ratio),J_DFT_low=float(rlo),J_DFT_high=float(rhi),baseline_J_DFT=float(baseline),c_correlation=float(corr),c_slope=float(slope));summary.append(row)
  nf=parts[1+len(methods)+k]/parts[0];nlo,nhi=ci(bs[:,1+len(methods)+k]/bs[:,0]);resfrac=parts[1+len(methods)+k]/(parts[0]-parts[1+k]);resrows.append(dict(model=name,method=method,Ni_selective_J=float(parts[1+len(methods)+k]),fraction_of_original=float(nf),fraction_low=float(nlo),fraction_high=float(nhi),fraction_of_remaining=float(resfrac)))
  target=y+c[idx,k];r2,pred=ridge_cv(X,target,groups,alpha)
  # Paired structure resampling of fixed OOF predictions; no refitting for this descriptive interval.
  ridges=[]
  byid={sid:np.flatnonzero(groups==sid) for sid in ids}
  for q in draws:
   ii=np.concatenate([byid[ids[i]] for i in q]);ridges.append(r2_score(target[ii],pred[ii]))
  cl,ch=ci(ridges);cvrows.append(dict(model=name,method=method,fixed_v1_alpha=alpha,residual_ridge_R2=r2,R2_low=float(cl),R2_high=float(ch),raw_fixed_ridge_R2=rawr2,v1_nested_ridge_R2=learn['full']['Ni_d']['candidate_nested_CV_R2']['ridge'],v1_nested_full_R2=learn['full']['Ni_d']['nested_CV_R2']))
  for i,sid in enumerate(ids):csrows.append(dict(model=name,structure=sid,method=method,c=float(c[i,k]),full_c=float(c[i,0]),Ni_selective_mean=float(np.mean(ni[i]-c[i,k]))))
  if method=='full':
   old=next(r for r in oldsummary if r['model']==name);validation.append(dict(model=name,fraction_difference=abs(fraction-float(old['common_J_fraction'])),ratio_difference=abs(ratio-float(old['projected_oracle_ratio']))));assert validation[-1]['fraction_difference']<1e-8 and validation[-1]['ratio_difference']<1e-8
 for method in ['Br_onsite','hopping','Br_s']:
  if method not in methods and not (method=='Br_s' and 'deep_bands_1_108' in methods):summary.append(dict(model=name,method=method,status='missing_saved_projection_reinference_not_authorized',fraction='',fraction_low='',fraction_high='',J_DFT='',J_DFT_low='',J_DFT_high='',baseline_J_DFT=float(baseline),c_correlation='',c_slope=''))
 vals=[r['fraction'] for r in summary if r['model']==name and r['method']!='full' and r['status']=='available']
 label='独立参考缺失，不能判读' if len(vals)<3 else '存在可识别的结构共同参考偏差' if min(vals)>=.3 else 'audit的40%主要是Ni d选择性误差被投影吸收' if max(vals)<.1 else '混合区间，不能统一识别'
 judgments.append(dict(model=name,independent_available=len(vals),judgment=label,min_fraction=min(vals) if vals else None,max_fraction=max(vals) if vals else None))
 print('analyzed',name,methods,flush=True)
 # Optional saved spectral reference, genuinely Ni d onsite independent by selected bands.
 alias={'NiBr2-G96-long':'NiBr2-existing-G96-epoch661'}.get(name,name);sp=M/'models'/alias/'per-structure.npz'
 if sp.exists():
  a=P.arr(sp);assert np.array_equal(a['structures'].astype(str),ids)
  # Original saved energies contain the actual deep band sums, no gauge removed.
  if np.max(abs(a['energies'][:,2]-v2['window_energies'][:,2]))>=1e-8:
   print('EXCLUDE incompatible saved spectrum',name,alias,flush=True);continue
  cb=a['energies'][:,:2].sum(1)/108-dft_band;commonb=180*cb
  bp=common_fit(x,z['total'],np.c_[z['total'],commonb])[0];bb=boot(lambda q:common_fit(x[q],z['total'][q],np.c_[z['total'],commonb][q]));yj=np.c_[dft,v2['window_energies'][:,2]-commonb];jp=jfit(x,yj)[0];jb=boot(lambda q:jfit(x[q],yj[q]));fl,fh=ci(bb[:,1]/bb[:,0]);rl,rh=ci(jb[:,1]/jb[:,0]);supplement.append(dict(model=name,method='deep_bands_1_108',fraction=float(bp[1]/bp[0]),fraction_low=float(fl),fraction_high=float(fh),J_DFT=float(jp[1]/jp[0]),J_DFT_low=float(rl),J_DFT_high=float(rh),c_correlation=float(np.corrcoef(cb,c[:,0])[0,1]),c_slope=float(np.polyfit(c[:,0],cb,1)[0])))

assert dftraw is not None
for method,target in [('Br_s',dftraw),('deep_bands_1_108',dft_band)]:
 yy=(target-target.mean())[:,None];beta,intercept,info=regress(x,yy,huber=False);bs=boot(lambda q:regress(x[q],yy[q],huber=False)[0][:,:,0]);bl,bh=ci(bs)
 robust=regress(x,yy,huber=True)[0][0,:,0]
 for k in range(x.shape[1]):drift.append(dict(reference=method,feature=['mean_cos_shell1_J13','mean_cos_shell2'][k],OLS_slope=float(beta[0,k,0]),CI95_low=float(bl[k]),CI95_high=float(bh[k]),Huber_slope=float(robust[k]),CI_excludes_zero=bool(bl[k]*bh[k]>0)))
 yj=np.c_[dft,dft-180*(target-target.mean())];jp=jfit(x,yj)[0];jb=boot(lambda q:jfit(x[q],yj[q]));bl,bh=ci(jb)
 save(E/f'DFT-{method}-J.json',dict(original_J13=float(jp[0]),aligned_J13=float(jp[1]),original_CI95=[float(bl[0]),float(bh[0])],aligned_CI95=[float(bl[1]),float(bh[1])],reference_std=float(target.std(ddof=1))))
np.savez_compressed(E/'DFT-references.npz',structures=ids,Br_s=dftraw,deep_bands_1_108=dft_band,X=x)
for path,rows in [('main-table.csv',summary),('Ni-selective.csv',resrows),('ridge-CV.csv',cvrows),('references-by-structure.csv',csrows),('DFT-drift.csv',drift),('audit-reproduction.csv',validation),('deep-band-supplement.csv',supplement)]:csvout(path,rows)
save(E/'judgments.json',judgments);P.finish();save(C/'analysis-finished.json',dict(done=True,main_rows=len(summary),available_rows=sum(r['status']=='available' for r in summary),bootstrap_replicates=len(draws),share_free_bytes=shutil.disk_usage('/share').free));print('ANALYSIS DONE',flush=True)
