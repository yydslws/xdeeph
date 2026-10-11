from tasklib import *
x=np.load(M/'reference.npz')['X'];defs=load(E/'layer-definitions.json');rows=[]
for m in load(E/'models.json'):
 dest=E/'models'/m['id']
 if not (dest/'completion.json').exists():continue
 a=np.load(dest/'binned-statistics.npz');total=a['total_first_order'];b,c,inf=regress(x,total[:,None],huber=True);w=np.minimum(1,1.345*inf['scale'][0][0]/np.maximum(abs(total-x@b[0,:,0]-c[0,0]),1e-30));dd=np.column_stack([np.ones(300),x]);sw=np.sqrt(w)
 for k in ['position','orbital','spin']:
  labs=defs['labels'][k] if k!='spin' else defs['spin_labels'];v=-np.linalg.lstsq(dd*sw[:,None],a[k+'_contribution']*sw[:,None],rcond=None)[0][1]/27
  for i,label in enumerate(labs):
   cnt=a[k+'_element_count'][i]*300;er=a[k+'_abs_error_sum'][:,i].sum();ref=a[k+'_abs_DFT_sum'][:,i].sum();rows.append(dict(model=m['id'],kind=k,bin=label,J13=v[i],MAE=er/cnt,relative_error=er/max(ref,1e-30),sensitivity_mean=a[k+'_abs_sensitivity_sum'][:,i].sum()/cnt))
 for k in ['position','orbital','spin']:
  r=sorted([r for r in rows if r['model']==m['id'] and r['kind']==k],key=lambda r:-abs(r['J13']));print(m['id'],k,[(r['bin'],round(r['J13'],6),round(r['MAE'],6),round(r['sensitivity_mean'],6)) for r in r[:5]])
csvout(E/'preview-completed-bin-points.csv',rows)
