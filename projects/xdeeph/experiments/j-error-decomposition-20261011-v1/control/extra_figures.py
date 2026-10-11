from tasklib import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
valid=list(csv.DictReader((E/'new-inference-first-order-validity.csv').open()));a=np.load(R/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz');fig,axs=plt.subplots(2,4,figsize=(14,7));rows=[]
for ax,m in zip(axs.ravel(),load(E/'models.json')):
 i=list(a['models']).index(m['id'].replace('NiBr2-',''));d=a['pred'][i,:300,2]-a['dft'][:300,2];t=np.load(E/'models'/m['id']/'binned-statistics.npz')['total_first_order'];dc=d-d.mean();tc=t-t.mean();ax.scatter(dc,tc,s=6,alpha=.65);lim=[min(dc.min(),tc.min()),max(dc.max(),tc.max())];ax.plot(lim,lim,'k--',lw=.6);ax.set_title(m['id'].replace('NiBr2-',''),fontsize=9);ax.set_xlabel('Centered exact valence energy error',fontsize=8);ax.set_ylabel('Centered occupied first-order error',fontsize=8)
 for sid,dd,tt in zip(a['structures'][:300],d,t):rows.append(dict(model=m['id'],structure_id=str(sid),exact_valence_energy_error=dd,occupied_first_order_energy_error=tt,exact_valence_error_centered=dd-d.mean(),occupied_first_order_error_centered=tt-t.mean()))
axs.ravel()[-1].axis('off');fig.tight_layout();fig.savefig(E/'per-structure-first-order-vs-valence.png',dpi=160);csvout(E/'per-structure-first-order-vs-valence.csv',rows)
rows=list(csv.DictReader((E/'formal-paired-bootstrap-J13.csv').open()));wanted={m['id'] for m in load(E/'models.json')};rr=[r for r in rows if r['model'] in wanted];v=np.array([float(r['estimate']) for r in rr]);lo=np.array([float(r['CI95_low']) for r in rr]);hi=np.array([float(r['CI95_high']) for r in rr]);fig,ax=plt.subplots(figsize=(8,4));ax.errorbar(range(len(rr)),v,yerr=[v-lo,hi-v],fmt='o',capsize=4);ax.axhline(1,color='k',ls='--');ax.axhline(0,color='grey',lw=.5);ax.set_xticks(range(len(rr)),[r['model'].replace('NiBr2-','') for r in rr],rotation=25,ha='right',fontsize=8);ax.set_ylabel('Valence J13(model) / J13(DFT), paired 95% CI');fig.tight_layout();fig.savefig(E/'paired-model-ratios.png',dpi=160)
