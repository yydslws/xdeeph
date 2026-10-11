from tasklib import *
import regression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
paths=[R/'HANDOFF.md',R/'AGENTS.md',M/'reference.npz',M/'DFT-training-occupied-eigenvalues.npy',M/'first-order-inputs.json',M/'models.json',R/'datasets/README.md',R/'control/basis-seeds-followup-20261010-v1/mechanism.py',R/'control/robust-implied-exchange-20261010-v1/regression.py']+list((M/'sensitivities').glob('*.npy'))
mods=sorted(p.parent for p in (M/'models').glob('*/completion.json') if (p.parent/'per-structure.npz').exists())
for d in mods:paths.extend([d/'completion.json',d/'per-structure.npz'])
inp=load(M/'first-order-inputs.json');paths.extend([Path(inp['source']),Path(inp['graph'])])
audit=R/'results/NiBr2/dft-label-audit-20261009-v1/dft';paths.extend([audit/'DFT-outlier-definition.json',audit/'eigenvalues.npz'])
track(paths);print('hash start complete',flush=True)
z=np.load(M/'reference.npz');x=z['X'];dft=z['dft'][:,2];ids=list(map(str,z['structures']))
y=np.column_stack([dft]+[np.load(d/'per-structure.npz')['energies'][:,2] for d in mods]);point=jfit(x,y)[0];assert abs(point[0]+.09416684493687023)<1e-10
rng=np.random.default_rng(20261011);draws=rng.integers(0,300,(2000,300));np.save(E/'bootstrap-structure-indices.npy',draws)
boot=[]
for i in range(0,2000,20):
 q=draws[i:i+20];boot.append(jfit(x[q],y[q]));
 if i%200==0:print('bootstrap',i,flush=True)
boot=np.concatenate(boot);np.savez_compressed(E/'paired-bootstrap.npz',J13=boot,model=np.array(['DFT']+[d.name for d in mods]))
rows=[]
for i,n in enumerate(['DFT']+[d.name for d in mods]):
 v=boot[:,i] if i==0 else boot[:,i]/boot[:,0];p=point[i] if i==0 else point[i]/point[0];lo,hi=np.quantile(v,[.025,.975]);rows.append(dict(model=n,quantity='DFT_J13_original_energy_unit' if i==0 else 'paired_J13_model_over_DFT',estimate=p,CI95_low=lo,CI95_high=hi,relative_half_width=(hi-lo)/(2*abs(p)),bootstrap_n=2000,seed=20261011))
csvout(E/'bootstrap-J13.csv',rows)
settings=[]
for name,h,factor,mask in [('baseline_Huber',True,1,None),('OLS',False,1,None),('Huber_threshold_x0.5',True,.5,None),('Huber_threshold_x2',True,2,None),('drop_DFT_audit_outliers',True,1,~np.isin(ids,load(audit/'DFT-outlier-definition.json')['outlier_ids']))]:
 regression.DELTA=1.345*factor;xx=x if mask is None else x[mask];yy=dft if mask is None else dft[mask];v=float(jfit(xx,yy[:,None],h)[0,0]);settings.append(dict(setting=name,n_structures=len(xx),band_first_1based=109,band_last_1based=288,J13=v,relative_change_from_baseline=v/point[0]-1))
regression.DELTA=1.345
ev=np.load(audit/'eigenvalues.npz');print('eigen fields',ev.files,flush=True)
# all500 source archive is reordered explicitly by structure ID
sidkey=next(k for k in ev.files if k in ('structures','structure_ids'));vv=ev['eigenvalues'];order=[list(map(str,ev[sidkey])).index(s) for s in ids];vv=vv[order]
assert np.max(abs(vv[:,:,108:288].sum(2).mean(1)-dft))<1e-7
for shift in [-10,10]:
 v=float(jfit(x,vv[:,:,108+shift:288+shift].sum(2).mean(1)[:,None])[0,0]);settings.append(dict(setting=f'valence_shift_{shift:+}',n_structures=300,band_first_1based=109+shift,band_last_1based=288+shift,J13=v,relative_change_from_baseline=v/point[0]-1))
csvout(E/'DFT-settings.csv',settings)
closure=[]
for d in mods:
 c=load(d/'completion.json');a=np.load(d/'per-structure.npz');parts=a['first_order_components'];linear=float(jfit(x,parts.sum(1)[:,None])[0,0]);exact=c['model_valence_J13']-c['DFT_valence_J13'];occ=a['energies'].sum(1)-z['dft'].sum(1);occj=float(jfit(x,occ[:,None])[0,0]);closure.append(dict(model=d.name,exact_valence_J13_error=exact,first_order_sum_J13_error=linear,linear_over_exact=linear/exact,relative_mismatch=abs(linear-exact)/abs(exact),occupied_energy_difference_Huber_J13=occj,per_structure_linear_vs_valence_correlation=np.corrcoef(parts.sum(1),a['energies'][:,2]-dft)[0,1],shared_weight_sum_minus_total=sum(c['onsite_components'])-linear))
csvout(E/'first-order-validity.csv',closure)
fig,ax=plt.subplots(figsize=(6,5));a=np.array([[r['exact_valence_J13_error'],r['first_order_sum_J13_error']] for r in closure]);ax.scatter(a[:,0],a[:,1]);lim=[min(a.min(),0),a.max()*1.05];ax.plot(lim,lim,'k--');ax.set(xlabel='Exact valence J13(model)-J13(DFT)',ylabel='Reused occupied sensitivity first-order J13',title='All available mechanism models');fig.tight_layout();fig.savefig(E/'first-order-vs-exact.png',dpi=160)
save(E/'initial-complete.json',dict(done=True,models=len(mods),DFT_stable=bool(rows[0]['relative_half_width']<.1 and max(abs(r['relative_change_from_baseline']) for r in settings)<.1),first_order_ratio_min=min(r['linear_over_exact'] for r in closure),first_order_ratio_max=max(r['linear_over_exact'] for r in closure)))
print(rows[0],settings,closure[:2],flush=True)
finish_hashes()
