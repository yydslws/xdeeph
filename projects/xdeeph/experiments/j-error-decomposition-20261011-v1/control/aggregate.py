from tasklib import *
import regression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
models=load(E/'models.json');defs=load(E/'layer-definitions.json');ref=np.load(M/'reference.npz');x=ref['X'];draws=np.load(E/'bootstrap-structure-indices.npy');design=np.column_stack([np.ones(300),x]);allrows=[];metrics=[];valid=[]
for m in models:
 dest=E/'models'/m['id'];a=np.load(dest/'binned-statistics.npz');assert load(dest/'receipt.json')['status']=='done';total=a['total_first_order'];beta,intercept,info=regress(x,total[:,None],huber=True);res=total-x@beta[0,:,0]-intercept[0,0];weights=np.minimum(1,1.345*info['scale'][0][0]/np.maximum(abs(res),1e-30))
 bins=np.column_stack([a[k+'_contribution'] for k in ['position','orbital','spin']]);coef=np.linalg.lstsq(design*np.sqrt(weights)[:,None],bins*np.sqrt(weights)[:,None],rcond=None)[0];contrib=-coef[1]/27;boot=[]
 for start in range(0,2000,25):
  q=draws[start:start+25];xx=x[q];yy=total[q][...,None];b,c,ii=regress(xx,yy,huber=True);rr=total[q]-np.einsum('bni,bi->bn',xx,b[:,:,0])-c[:,0,None];ww=np.minimum(1,1.345*np.array(ii['scale'])[:,0,None]/np.maximum(abs(rr),1e-30));dd=design[q];bb=bins[q];lhs=np.einsum('bni,bn,bnj->bij',dd,ww,dd);rhs=np.einsum('bni,bn,bnt->bit',dd,ww,bb);boot.append(-np.linalg.solve(lhs,rhs)[:,1]/27)
 boot=np.concatenate(boot);np.savez_compressed(dest/'bin-bootstrap.npz',contribution=boot);lo,hi=np.quantile(boot,[.025,.975],axis=0);offset=0
 for kind in ['position','orbital','spin']:
  labs=defs['labels'][kind] if kind!='spin' else defs['spin_labels'];n=len(labs)
  assert abs(contrib[offset:offset+n].sum()+beta[0,0,0]/27)<1e-8
  for j,label in enumerate(labs):
   k=offset+j;allrows.append(dict(model=m['id'],decomposition=kind,bin=label,J13_first_order_contribution_original_energy_unit=contrib[k],CI95_low=lo[k],CI95_high=hi[k],fraction_of_total_first_order=contrib[k]/(-beta[0,0,0]/27),bootstrap_n=2000,bootstrap_seed=20261011,weights='refit total first-order Huber per resample; shared across all bins',sensitivity='occupied1-288; approximate for valence109-288'))
   er=a[kind+'_abs_error_sum'][:,j].sum();den=a[kind+'_abs_DFT_sum'][:,j].sum();cnt=float(a[kind+'_element_count'][j]*300);metrics.append(dict(model=m['id'],decomposition=kind,bin=label,MAE_abs_complex_error=er/cnt,relative_L1_error=er/max(den,1e-30),DFT_mean_abs=den/cnt,mean_abs_sensitivity=a[kind+'_abs_sensitivity_sum'][:,j].sum()/cnt,element_occurrences=cnt,spin_metric_note='2*sum|Pauli coefficient| divided by full original element count per channel' if kind=='spin' else 'all directed physical spinor entries including zero entries'))
  offset+=n
 spin_total=float(contrib[-3:].sum());spin_lo,spin_hi=np.quantile(boot[:,-3:].sum(1),[.025,.975]);allrows.append(dict(model=m['id'],decomposition='spin_summary',bin='hx_hy_hz_combined',J13_first_order_contribution_original_energy_unit=spin_total,CI95_low=spin_lo,CI95_high=spin_hi,fraction_of_total_first_order=spin_total/(-beta[0,0,0]/27),bootstrap_n=2000,bootstrap_seed=20261011,weights='refit total first-order Huber per resample; shared across all bins',sensitivity='occupied1-288; approximate for valence109-288'));c=load(dest/'completion.json');valid.append(dict(model=m['id'],max_per_structure_bin_closure_abs=c['max_closure_abs'],total_first_order_J13=-beta[0,0,0]/27,max_regression_bin_closure_abs=max(abs(sum(r['J13_first_order_contribution_original_energy_unit'] for r in allrows if r['model']==m['id'] and r['decomposition']==kind)+beta[0,0,0]/27) for kind in ['position','orbital','spin'])))
 print('aggregate',m['id'],flush=True)
csvout(E/'bin-J13-contributions.csv',allrows);csvout(E/'bin-matrix-errors.csv',metrics);csvout(E/'bin-closure.csv',valid)
for kind in ['position','orbital','spin']:
 labs=defs['labels'][kind] if kind!='spin' else defs['spin_labels'];score={l:sum(abs(r['J13_first_order_contribution_original_energy_unit']) for r in allrows if r['decomposition']==kind and r['bin']==l) for l in labs};top=sorted(labs,key=lambda l:-score[l])[:8];fig,ax=plt.subplots(figsize=(10,5));width=.8/len(models)
 for i,m in enumerate(models):
  rr=[next(r for r in allrows if r['model']==m['id'] and r['decomposition']==kind and r['bin']==l) for l in top];v=np.array([r['J13_first_order_contribution_original_energy_unit'] for r in rr]);low=np.array([r['CI95_low'] for r in rr]);high=np.array([r['CI95_high'] for r in rr]);ax.errorbar(np.arange(len(top))+(i-3)*width,v,yerr=[np.maximum(v-low,0),np.maximum(high-v,0)],fmt='o',capsize=2,label=m['id'].replace('NiBr2-',''))
 ax.axhline(0,color='k',lw=.5);ax.set_xticks(np.arange(len(top)),top,rotation=30,ha='right',fontsize=8);ax.set_ylabel('Approximate occupied-sensitivity J13 error contribution');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(E/(kind+'-contributions.png'),dpi=160)
finish_hashes();save(E/'aggregate-complete.json',dict(done=True,models=7,bootstrap_n=2000,max_bin_closure=max(r['max_per_structure_bin_closure_abs'] for r in valid)))
