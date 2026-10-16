from advance import *
rows=[]
for p in (E/'decomp').glob('*/bins.csv'):
 if (p.parent/'receipt.json').exists():rows+=csvread(p)
out=[]
for m in load(C/'models.json'):
 source=m['id']
 for kind in ['all_occupied','valence']:
  rr=[r for r in rows if r['source']==source and r['band_range']==kind];ids=sorted({r['structure_id'] for r in rr});names=sorted({r['bin'] for r in rr});lookup={(r['structure_id'],r['bin']):float(r['contribution_eV']) for r in rr};co,bo,rm,r2=regress([[lookup[s,n] for n in names] for s in ids],ids)
  rank=sorted(range(len(names)),key=lambda j:abs(co[0,j]),reverse=True)[:5]
  out.append(dict(source=source,band_range=kind,structures=len(ids),top=[dict(bin=names[j],J1_error_meV=float(co[0,j])) for j in rank],sum_J1_error_meV=float(co[0].sum())))
save(E/'preview.json',out)
