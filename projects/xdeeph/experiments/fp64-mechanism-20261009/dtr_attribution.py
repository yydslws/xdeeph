from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
a=rows(OUT/'partition-directions.csv');result=[]
for mat in ('CrI3','NiBr2'):
 for run in dict.fromkeys(r['run_id']for r in a if r['material']==mat and not r['run_id'].endswith('-long')):
  change={p:[]for p in ('onsite','hopping','near-target','target-heterobond','other-hopping')};total=[]
  for f in [r for r in a if r['material']==mat and r['run_id']==run and r['partition']=='full_canonical']:
   grouped={stage:{r['partition']:r for r in a if (r['material'],r['run_id'],r['structure_id'],r['direction'])==(mat,run+suffix,f['structure_id'],f['direction'])}for stage,suffix in [('short',''),('long','-long')]}
   fs,fl=grouped['short']['full_canonical'],grouped['long']['full_canonical'];D0=float(fs['DTR']);D1=float(fl['DTR']);total.append(D1-D0)
   for part in change:
    q0=float(grouped['short'][part]['residual_squared'])/(float(fs['response'])+1e-12)**2;q1=float(grouped['long'][part]['residual_squared'])/(float(fl['response'])+1e-12)**2
    change[part].append((q1-q0)/(D1+D0))
  delta=float(np.mean(total));assert np.isclose(np.mean(change['onsite'])+np.mean(change['hopping']),delta,rtol=1e-9,atol=1e-15)
  assert np.isclose(np.mean(change['target-heterobond'])+np.mean(change['other-hopping']),np.mean(change['hopping']),rtol=1e-9,atol=1e-15)
  for part,values in change.items():result.append({'material':mat,'pair':run,'partition':part,'full_DTR_change':delta,'exact_DTR_change_contribution':float(np.mean(values)),'share_of_DTR_change':float(np.mean(values))/delta})
write_csv(OUT/'DTR-change-attribution.csv',result)
for mat in ('CrI3','NiBr2'):
 for run in dict.fromkeys(r['pair']for r in result if r['material']==mat):
  p={r['partition']:r for r in result if r['material']==mat and r['pair']==run};print(mat,run,[(k,p[k]['share_of_DTR_change'])for k in ('onsite','hopping','target-heterobond')])
