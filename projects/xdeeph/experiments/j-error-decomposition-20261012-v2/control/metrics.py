from tasklib import *
from regression import DELTA

def contribution(x,total,bins):
 b,a,info=regress(x,total[...,None],huber=True)
 if x.ndim==2:
  residual=total-x@b[0,:,0]-a[0,0];weights=np.minimum(1,DELTA*info['scale'][0][0]/np.maximum(abs(residual),1e-30));d=np.column_stack([np.ones(len(x)),x]);coef=np.linalg.lstsq(d*np.sqrt(weights)[:,None],bins*np.sqrt(weights)[:,None],rcond=None)[0];return -b[0,0,0]/27,-coef[1]/27
 residual=total-np.einsum('bni,bi->bn',x,b[:,:,0])-a[:,0,None];weights=np.minimum(1,DELTA*np.array(info['scale'])[:,0,None]/np.maximum(abs(residual),1e-30));d=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=-1);lhs=np.einsum('bni,bn,bnj->bij',d,weights,d);rhs=np.einsum('bni,bn,bnt->bit',d,weights,bins);return -b[:,0,0]/27,-np.linalg.solve(lhs,rhs)[:,1]/27

def analyze(models,dest,model_root=None):
 model_root=model_root or E/"models"
 dest.mkdir(exist_ok=True,parents=True);ref=np.load(M/'reference.npz');x=ref['X'];ev=np.load(M/'DFT-training-occupied-eigenvalues.npy');dft=np.column_stack([ev[:,:,lo-1:hi].sum(2).mean(1) for lo,hi in WINDOWS]);draws=np.load(E/'bootstrap-structure-indices.npy');defs=load(E/'layer-definitions.json');labels=defs['labels']['position'];closure=[];windows=[];onsite=[];paired=[];fullbins=[]
 oldreport={r['model']:r for r in csv.DictReader((M.parent/'NiBr2/trajectory-report/checkpoint-metrics.csv').open())}
 for model in models:
  path=model_root/model['id'];a=np.load(path/'binned-statistics.npz');assert list(map(str,a['structures']))==list(map(str,ref['structures']));tot=a['total_first_order'];bins=np.column_stack([a[k+'_contribution'] for k in ['position','orbital','spin']]);old=a['old_position_contribution'];pe=a['window_energies'];yy=np.column_stack([dft,pe]);j=jfit(x,yy)[0];lin,c=contribution(x,tot,bins);olin,oc=contribution(x,old.sum(1),old);bsj=[];bsl=[];bsc=[];bso=[]
  for start in range(0,len(draws),25):
   q=draws[start:start+25];bsj.append(jfit(x[q],yy[q]));ll,cc=contribution(x[q],tot[q],bins[q]);bsl.append(ll);bsc.append(cc);oo,co=contribution(x[q],old[q].sum(2),old[q]);bso.append(co)
  bj=np.concatenate(bsj);bl=np.concatenate(bsl);bc=np.concatenate(bsc);bo=np.concatenate(bso);exact=j[9]-j[2];ratio=lin/exact;br=bl/(bj[:,9]-bj[:,2]);lo,hi=np.quantile(br,[.025,.975]);closure.append(dict(model=model['id'],exact_J13_error=exact,first_order_J13_error=lin,linear_over_exact=ratio,CI95_low=lo,CI95_high=hi,usable_0p8_to_1p2=bool(.8<=ratio<=1.2),old_linear_over_exact=olin/exact,bootstrap_n=len(draws)))
  for i,(low,high) in enumerate(WINDOWS):
   rat=bj[:,i+7]/bj[:,i];l,h=np.quantile(rat,[.025,.975]);windows.append(dict(model=model['id'],window=f'{low}-{high}',DFT_J13=j[i],model_J13=j[i+7],ratio=j[i+7]/j[i],CI95_low=l,CI95_high=h,bootstrap_n=len(draws),paired=True))
  for name,cols in [('Br_onsite_gap',['Br_onsite']),('Ni_semicore_onsite_gap',['Ni_onsite_semicore_touch']),('Ni_valence_onsite_gap',['Ni_onsite_valence']),('Ni_onsite_gap',['Ni_onsite_semicore_touch','Ni_onsite_valence'])]:
   ix=[labels.index(k) for k in cols];v=c[ix].sum();ov=oc[ix].sum();l,h=np.quantile(bc[:,ix].sum(1),[.025,.975]);onsite.append(dict(model=model['id'],trajectory=model.get('trajectory'),epoch=model['epoch'],quantity=name,new_value=v,CI95_low=l,CI95_high=h,old_same_inference_value=ov,old_trajectory_report_value=oldreport.get(model['id'],{}).get(name,''),new_minus_old=v-ov,closure_usable=bool(.8<=ratio<=1.2)))
  offset=0
  for kind in ['position','orbital','spin']:
   labs=defs['labels'][kind] if kind!='spin' else defs['spin_labels']
   for z,label in enumerate(labs):
    z+=offset;l,h=np.quantile(bc[:,z],[.025,.975]);fullbins.append(dict(model=model['id'],decomposition=kind,bin=label,new_value=c[z],CI95_low=l,CI95_high=h,closure_usable=bool(.8<=ratio<=1.2)))
   offset+=len(labs)
  for i,label in enumerate(labels):
   l,h=np.quantile(bc[:,i],[.025,.975]);ol,oh=np.quantile(bo[:,i],[.025,.975]);paired.append(dict(model=model['id'],bin=label,new_value=c[i],new_CI95_low=l,new_CI95_high=h,old_value=oc[i],old_CI95_low=ol,old_CI95_high=oh,new_minus_old=c[i]-oc[i],closure_usable=bool(.8<=ratio<=1.2)))
  np.savez_compressed(path/'corrected-metrics-bootstrap.npz',window_J13=bj,linear_J13=bl,position_contribution=bc,old_position_contribution=bo)
  print('metrics',model['id'],ratio,flush=True)
 for name,rows in [('first-order-closure.csv',closure),('window-stability.csv',windows),('onsite-gap-comparison.csv',onsite),('position-old-new-comparison.csv',paired),('corrected-all-bin-contributions.csv',fullbins)]:csvout(dest/name,rows)
 return closure,windows,onsite,paired

def trajectory_gaps(models):
 x=np.load(M/'reference.npz')['X'];draws=np.load(E/'bootstrap-structure-indices.npy');defs=load(E/'layer-definitions.json');labels=defs['labels']['position'];oldreport={r['model']:r for r in csv.DictReader((M.parent/'NiBr2/trajectory-report/checkpoint-metrics.csv').open())};rows=[];full=[]
 for m in models:
  a=np.load(E/'models'/m['id']/'binned-statistics.npz');tot=a['total_first_order'];bins=np.column_stack([a[k+'_contribution'] for k in ['position','orbital','spin']]);old=a['old_position_contribution'];linear,c=contribution(x,tot,bins);olin,oc=contribution(x,old.sum(1),old);boots=[]
  for start in range(0,2000,25):
   q=draws[start:start+25];ll,cc=contribution(x[q],tot[q],bins[q]);boots.append(cc)
  b=np.concatenate(boots);offset=0
  for kind in ['position','orbital','spin']:
   labs=defs['labels'][kind] if kind!='spin' else defs['spin_labels']
   for i,label in enumerate(labs):
    z=offset+i;lo,hi=np.quantile(b[:,z],[.025,.975]);full.append(dict(model=m['id'],epoch=m['epoch'],decomposition=kind,bin=label,new_value=c[z],CI95_low=lo,CI95_high=hi))
   offset+=len(labs)
  for name,cols in [('Br_onsite_gap',['Br_onsite']),('Ni_semicore_onsite_gap',['Ni_onsite_semicore_touch']),('Ni_valence_onsite_gap',['Ni_onsite_valence']),('Ni_onsite_gap',['Ni_onsite_semicore_touch','Ni_onsite_valence'])]:
   ix=[labels.index(k) for k in cols];v=c[ix].sum();ov=oc[ix].sum();lo,hi=np.quantile(b[:,ix].sum(1),[.025,.975]);rows.append(dict(model=m['id'],trajectory=m.get('trajectory'),epoch=m['epoch'],quantity=name,new_value=v,CI95_low=lo,CI95_high=hi,old_same_inference_value=ov,old_trajectory_report_value=oldreport.get(m['id'],{}).get(name,''),new_minus_old=v-ov,closure_usable='not tested; trajectory attribution only'))
  print('trajectory attribution',m['id'],flush=True)
 csvout(E/'trajectory-bin-contributions.csv',full)
 return rows
