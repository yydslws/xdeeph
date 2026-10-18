from response_core import *
import itertools
from pilot_recovery import root_for

def fit(rows,meta,minangle):
 select=[r for r in rows if r['kind']=='pair' and r['angle']>=minangle];K={};blocks=sorted(set(k for r in select for k in r['blocks_meV']));keys=['delta_full_meV','delta_frozen_meV',*blocks];rmse={}
 for key in keys:
  mat=np.zeros((2,2));res=[]
  for a,b in itertools.product(range(2),repeat=2):
   x=[];y=[]
   for deg in [5,10,15,20]:
    if deg<minangle:continue
    group=[r for r in select if r['a']==a and r['b']==b and r['angle']==deg];assert len(group)==4
    val=sum(r['si']*r['sj']*(r[key] if key in r else r['blocks_meV'].get(key,0)) for r in group)/4;x.append(np.deg2rad(deg)**2);y.append(val)
   x,y=np.array(x),np.array(y);coef=float(x@y/(x@x));mat[a,b]=coef;res.extend(y-x*coef)
  K[key]=mat.tolist();rmse[key]=float(np.sqrt(np.mean(np.array(res)**2)))
 M=np.array(meta['M']);projection={key:float(np.sum(np.array(mat)*M)/np.sum(M*M)) for key,mat in K.items()};singles=[]
 for site,axis,source in itertools.product([meta['i'],meta['j']],range(2),['full','frozen']):
  group=[r for r in rows if r['kind']=='single' and r['site']==site and r['axis']==axis and r['angle']>=minangle];q=np.array([np.deg2rad(r['angle'])*r['sign'] for r in group]);y=np.array([r['delta_'+source+'_meV'] for r in group]);A=np.c_[q,q*q/2];c=np.linalg.lstsq(A,y,rcond=None)[0];res=y-A@c;singles.append(dict(site=site,axis=axis,source=source,torque_meV=float(c[0]),K_meV=float(c[1]),RMSE_meV=float(np.sqrt(np.mean(res**2))),max_residual_meV=float(abs(res).max())))
 rawres={}
 for source in ['full','frozen']:
  res=[]
  for r in select:
   q1,q2=np.deg2rad(r['angle'])*np.array([r['si'],r['sj']]);left=next(s for s in singles if s['site']==meta['i'] and s['axis']==r['a'] and s['source']==source);right=next(s for s in singles if s['site']==meta['j'] and s['axis']==r['b'] and s['source']==source);f=left['torque_meV']*q1+right['torque_meV']*q2+(left['K_meV']*q1*q1+right['K_meV']*q2*q2)/2+K['delta_'+source+'_meV'][r['a']][r['b']]*q1*q2;res.append(r['delta_'+source+'_meV']-f)
  rawres[source]=dict(RMSE_meV=float(np.sqrt(np.mean(np.array(res)**2))),max_abs_meV=float(max(abs(np.array(res)))))
 return dict(K_meV=K,Keff_meV=projection,J_meV={s:-projection['delta_'+s+'_meV']/2 for s in ['full','frozen']},mixed_fit_RMSE_meV=rmse,singles=singles,raw_pair_fit=rawres)

def ci(x):
 a=np.asarray(x);a=a[np.isfinite(a)]
 return [float(v) for v in np.quantile(a,[.025,.975])] if len(a) else None

def local_summary():
 summary=[];bystructure=[];blockrows=[];energyblockrows=[];globalrows=[];draws=np.random.default_rng(20261018).integers(0,4,(2000,4))
 for mi,m in enumerate(MS):
  fits=[];ids=[];globals_=[];energyrefs=[];globalrefs=[];globalmax=[]
  for si,s in enumerate(SEL[m['material']]['selected']):
   phase='pilot' if mi in [0,8] and si<2 else 'full';root=root_for(phase,m['id'],s['id']);path=root/'statistics.json'
   completion=root/'completion.json';receipt=root/'run/receipt.json'
   if not path.exists() or not completion.exists() or not receipt.exists():continue
   if not json.loads(completion.read_text()).get('done') or not json.loads(receipt.read_text()).get('scratch_deleted'):continue
   d=json.loads(path.read_text());globalroot=E/'pilot-global'/m['id']/s['id']
   if (globalroot/'completion.json').exists() and json.loads((globalroot/'completion.json').read_text())['done']:
    corrected=json.loads((globalroot/'statistics.json').read_text());d['rows']=[q for q in d['rows'] if q['kind']!='global']+[q for q in corrected['rows'] if q['kind']=='global']
   r=fit(d['rows'],d['meta'],5);wide=fit(d['rows'],d['meta'],10);save(root/'fit.json',dict(main=r,angles_10_20=wide));fits.append((r,wide));ids.append(s['id']);energyrefs.append(next(q for q in d['rows'] if q['kind']=='pair' and q['angle']==20 and q['a']==0 and q['b']==0 and q['si']==1 and q['sj']==1))
   globalrefs.append(next(q for q in d['rows'] if q['kind']=='global' and q['angle']==20 and q['sign']==1));globalmax.append(max(abs(q['delta_full_meV']) for q in d['rows'] if q['kind']=='global'))
   f=r['Keff_meV']['delta_full_meV'];z=r['Keff_meV']['delta_frozen_meV'];f2=wide['Keff_meV']['delta_full_meV'];z2=wide['Keff_meV']['delta_frozen_meV'];bystructure.append(dict(model=m['id'],structure=s['id'],K_full_meV=f,K_frozen_meV=z,ratio=f/z if abs(z)>=.01 else None,K_full_10_20_meV=f2,K_frozen_10_20_meV=z2,ratio_10_20=f2/z2 if abs(z2)>=.01 else None,full_raw_RMSE_meV=r['raw_pair_fit']['full']['RMSE_meV'],frozen_raw_RMSE_meV=r['raw_pair_fit']['frozen']['RMSE_meV']))
   for row in d['rows']:
    if row['kind']=='global' and (d['meta'].get('global_full_rotates_ligand_moments') or (globalroot/'completion.json').exists()):globalrows.append(dict(model=m['id'],structure=s['id'],angle=row['angle'],sign=row['sign'],full_meV=row['delta_full_meV'],frozen_meV=row['delta_frozen_meV'],relax_meV=row['relax_meV']))
  if len(fits)!=4:summary.append(dict(model=m['id'],material=m['material'],complete=False,structures=len(fits)));continue
  full=np.array([r['Keff_meV']['delta_full_meV'] for r,w in fits]);frozen=np.array([r['Keff_meV']['delta_frozen_meV'] for r,w in fits]);delta=full-frozen;fb=full[draws].mean(1);zb=frozen[draws].mean(1);db=delta[draws].mean(1);ratio=float(full.mean()/frozen.mean()) if abs(frozen.mean())>=.01 else None;ratios=np.divide(fb,zb,out=np.full(len(fb),np.nan),where=abs(zb)>=.01);row=dict(model=m['id'],material=m['material'],complete=True,structures=4,K_full_meV=float(full.mean()),K_frozen_meV=float(frozen.mean()),K_full_CI=ci(fb),K_frozen_CI=ci(zb),ratio=ratio,ratio_CI=ci(ratios),bootstrap_ratio_valid_replicates=int(np.isfinite(ratios).sum()),delta_K_meV=float(delta.mean()),delta_K_CI=ci(db),J_full_meV=float(-full.mean()/2),J_frozen_meV=float(-frozen.mean()/2),judgement='NA' if ratio is None else ('冻结响应已基本代表模型的完整磁构型依赖' if abs(ratio-1)<.05 else '完整响应显著偏离冻结场' if abs(ratio-1)>.2 else '5–20%中间区'))
  widefull=np.array([w['Keff_meV']['delta_full_meV'] for r,w in fits]);widefrozen=np.array([w['Keff_meV']['delta_frozen_meV'] for r,w in fits]);row['ratio_10_20']=float(widefull.mean()/widefrozen.mean()) if abs(widefrozen.mean())>=.01 else None;row['raw_full_RMSE_mean_meV']=float(np.mean([r['raw_pair_fit']['full']['RMSE_meV'] for r,w in fits]));row['raw_frozen_RMSE_mean_meV']=float(np.mean([r['raw_pair_fit']['frozen']['RMSE_meV'] for r,w in fits]));contrib={}
  for name in sorted(set(k for r,w in fits for k in r['Keff_meV'] if not k.startswith('delta_'))):contrib[name]=np.array([r['Keff_meV'].get(name,0.) for r,w in fits])
  l1=sum(abs(v.mean()) for v in contrib.values());total=sum(contrib.values());closure=np.divide(total[draws].mean(1),db,out=np.full(len(db),np.nan),where=abs(db)>=.01);row.update(first_order_closure=float(total.mean()/delta.mean()) if abs(delta.mean())>=.01 else None,closure_CI=ci(closure));coarse={}
  for name,values in contrib.items():
   key='/'.join(name.split('/')[:2]);coarse[key]=coarse.get(key,0)+values
  row['blocks']={}
  for name,values in {**contrib,**{'GROUP:'+k:v for k,v in coarse.items()}}.items():
   frac=np.divide(values[draws].mean(1),db,out=np.full(len(db),np.nan),where=abs(db)>=.01);entry=dict(model=m['id'],block=name,K_contribution_meV=float(values.mean()),absolute_share_of_fine_L1=float(abs(values.mean())/l1) if l1>1e-12 else None,K_contribution_CI=ci(values[draws].mean(1)),share=float(values.mean()/delta.mean()) if abs(delta.mean())>=.01 else None,share_CI=ci(frac));blockrows.append(entry)
   if name.startswith('GROUP:'):row['blocks'][name[6:]]=entry
  row['dominant_block']=max(contrib,key=lambda k:abs(contrib[k].mean())) if l1>1e-12 else 'NA'
  er=np.array([v['relax_meV'] for v in energyrefs]);erb=er[draws].mean(1);row['delta_E_relax_20_meV']=float(er.mean());row['delta_E_relax_20_CI']=ci(erb);ec={};energyfine={}
  for name in sorted(set(k for v in energyrefs for k in v['blocks_meV'])):
   values=np.array([v['blocks_meV'].get(name,0) for v in energyrefs]);energyfine[name]=values;key='/'.join(name.split('/')[:2]);ec[key]=ec.get(key,0)+values
  row['energy_blocks']={};el1=sum(abs(v.mean()) for v in energyfine.values());row['energy_dominant_block']=max(energyfine,key=lambda k:abs(energyfine[k].mean())) if el1>1e-12 else 'NA'
  for name,values in energyfine.items():
   eshare=np.divide(values[draws].mean(1),erb,out=np.full(len(erb),np.nan),where=abs(erb)>=1e-6);energyblockrows.append(dict(model=m['id'],block=name,contribution_meV=float(values.mean()),contribution_CI=ci(values[draws].mean(1)),signed_share=float(values.mean()/er.mean()) if abs(er.mean())>=1e-6 else None,signed_share_CI=ci(eshare),absolute_share_of_fine_L1=float(abs(values.mean())/el1) if el1>1e-12 else None))
  for name,values in ec.items():
   shares=np.divide(values[draws].mean(1),erb,out=np.full(len(erb),np.nan),where=abs(erb)>=1e-6);row['energy_blocks'][name]=dict(contribution_meV=float(values.mean()),CI=ci(values[draws].mean(1)),share=float(values.mean()/er.mean()) if abs(er.mean())>=1e-6 else None,share_CI=ci(shares))
  row['global_20']={}
  for key in ['delta_full_meV','delta_frozen_meV','relax_meV']:
   vals=np.array([v[key] for v in globalrefs]);row['global_20'][key]=dict(mean=float(vals.mean()),CI=ci(vals[draws].mean(1)))
  row['global_full_max_abs_meV']=float(max(globalmax))
  esum=sum(ec.values());row['energy_closure']=float(esum.mean()/er.mean()) if abs(er.mean())>=1e-6 else None;row['energy_closure_CI']=ci(np.divide(esum[draws].mean(1),erb,out=np.full(len(erb),np.nan),where=abs(erb)>=1e-6));summary.append(row)
 csvout(E/'energy-block-contributions.csv',energyblockrows);csvout(E/'local-by-structure.csv',bystructure);csvout(E/'block-contributions.csv',blockrows);csvout(E/'global-rotation.csv',globalrows);save(E/'local-summary.json',summary);return summary

if __name__=='__main__':local_summary()
