import os,sys,json,csv
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path.insert(0,str(B))
from storage_slim import save,write,protect
plan=json.loads((R/'control/checkpoint-learning-20261010-v1/plan.json').read_text());p=next(x for x in plan['points'] if x['material']=='NiBr2');old=R/'results/summaries/checkpoint-learning-20261010-v1';d=B/'ni-reduction-validation';rows=[]
for name in ['band-exchange-Huber.csv','onsite-contributions.csv','attribution-closure.csv','structure-energies-and-MAE.csv']:
 a=[r for r in csv.DictReader((old/name).open()) if r['label']==p['label'] and int(r['epoch'])==p['epoch'] and r['mode']==p['mode']];b=list(csv.DictReader((d/name).open()));assert len(a)==len(b)
 for i,(x,y) in enumerate(zip(a,b)):
  for k in y:
   try:xx=float(x[k]);yy=float(y[k])
   except ValueError:assert x[k]==y[k];continue
   err=abs(xx-yy);assert err<=1e-14,(name,k,err);rows.append(dict(table=name,row=i,field=k,old=xx,new=yy,difference=err,bitwise=xx==yy))
write(B/'ni-reduction-comparison.csv',rows)
r=json.loads((d/'receipt.json').read_text());before=r['source_hashes'];after=protect(before);assert before==after
save(B/'ni-reduction-validation.json',dict(done=True,comparisons=len(rows),max_difference=max(r['difference'] for r in rows),all_bitwise=all(r['bitwise'] for r in rows),source_before=before,source_after=after,source_unchanged=True,new_inference=False,notes='single checkpoint columns sliced into new contiguous arrays; same np.linalg.lstsq/Huber definitions, ratios differ at fp64 roundoff'))
print('NI_REDUCTION_VALIDATED',len(rows),max(r['difference'] for r in rows))
