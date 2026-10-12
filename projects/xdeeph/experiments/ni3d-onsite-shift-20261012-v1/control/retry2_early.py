from onsite_lib import *
rows=[]
for m in load(E/'models.json'):
 z=np.load(E/'retry2/models'/m['id']/'extraction.npz');a=z['a'];rows.append(dict(model=m['id'],mean=float(a.mean()),std=float(a.std(ddof=1)),mean_over_std=float(a.mean()/a.std(ddof=1))))
csvout(E/'early-shift-summary.csv',rows)
x=np.load(M/'reference.npz')['X'];dft=np.load(M/'DFT-training-occupied-eigenvalues.npy')[:,:,108:288].sum(2).mean(1)
for m in load(E/'models.json'):
 p=E/'retry2/models'/m['id']/'statistics.npz'
 if not p.exists():continue
 z=np.load(p);j=jfit(x,np.column_stack([dft,z['energies']]))[0];lin,c=contribution(x,z['total'],z['a_b_c'])
 print(m['id'],'ratios',j[1:]/j[0],'a/b/c',c,flush=True)
print(rows,flush=True)
