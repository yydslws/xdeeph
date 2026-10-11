from tasklib import *
a=np.load(R/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz');x=a['X'][:300];y=np.column_stack([a['dft'][:300,2],a['pred'][:,:300,2].T]);draws=np.load(E/'bootstrap-structure-indices.npy');point=jfit(x,y)[0];boots=[]
for i in range(0,2000,25):
 q=draws[i:i+25];boots.append(jfit(x[q],y[q]))
boot=np.concatenate(boots);rows=[]
for i,n in enumerate(a['models']):
 rat=boot[:,i+1]/boot[:,0];lo,hi=np.quantile(rat,[.025,.975]);rows.append(dict(model='NiBr2-'+n,quantity='paired_valence_J13_model_over_DFT_train300',estimate=point[i+1]/point[0],CI95_low=lo,CI95_high=hi,bootstrap_n=2000,seed=20261011))
csvout(E/'formal-paired-bootstrap-J13.csv',rows)
# Extend validity checks to formal models using existing first-order records when available.
prior=R/'results/NiBr2/band-exchange-first-order-20261010-v1';rows=[]
for n in ['G96-short','G96-long']:
 p=prior/'first-order-training-energies.csv';track([p]);rr=[r for r in csv.DictReader(p.open()) if r['model']==n];by={r['structure_id']:r for r in rr};tot=np.array([float(by[str(s)]['delta_E1']) for s in a['structures'][:300]]);linear=float(jfit(x,tot[:,None])[0,0]);ii=list(a['models']).index(n);exact=float(point[ii+1]-point[0]);rows.append(dict(model='NiBr2-'+n,exact_valence_J13_error=exact,first_order_sum_J13_error=linear,linear_over_exact=linear/exact,relative_mismatch=abs(linear-exact)/abs(exact)))
csvout(E/'formal-first-order-validity.csv',rows);print(rows,flush=True)
