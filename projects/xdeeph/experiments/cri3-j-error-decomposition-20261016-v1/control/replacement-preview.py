from advance import *
rows=[]
for p in (E/'replace').glob('*/replacement.csv'):
 if (p.parent/'receipt.json').exists():rows+=csvread(p)
out=[]
for m in load(C/'models.json'):
 source=m['id']
 for kind in ['all_occupied','valence']:
  for sel in load(C/'replacement-selection.json')[source]:
   rr=sorted([r for r in rows if r['source']==source and r['band_range']==kind and r['replaced_bins']==sel],key=lambda r:r['structure_id'])
   if len(rr)<40:continue
   co,bo,rm,r2=regress([[float(r[k]) for k in ['energy_eV','DFT_energy_eV','original_model_energy_eV']] for r in rr],[r['structure_id'] for r in rr]);out.append(dict(source=source,band_range=kind,replacement=sel,structures=len(rr),DFT_J1=float(co[0,1]),original_J1=float(co[0,2]),replaced_J1=float(co[0,0]),ratio=float(co[0,0]/co[0,1]),excess_removed=float((co[0,2]-co[0,0])/(co[0,2]-co[0,1]))))
save(E/'replacement-preview.json',out)
