from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
OUT=Path(__file__).parent
m=rows(OUT/'partition-models.csv');official=rows(ROOT/'results/summaries/se-taylor-v1-fp64/models.csv');errors=[]
for a in official:
 r=next(r for r in m if r['material']==a['material'] and r['run_id']==a['run_id'] and r['partition']=='full_canonical');errors.append(abs(float(r['DTR'])/float(a['DTR_fp64'])-1))
assert max(errors)<1e-7,max(errors)
detail=rows(OUT/'partition-directions.csv');maxadd=0
for f in [r for r in detail if r['partition']=='full_canonical']:
 rs=[r for r in detail if (r['material'],r['run_id'],r['structure_id'],r['direction'])==(f['material'],f['run_id'],f['structure_id'],f['direction'])]
 p={r['partition']:float(r['residual_squared']) for r in rs}
 err=abs((p['onsite']+p['hopping'])/p['full_canonical']-1);assert err<1e-10;maxadd=max(maxadd,err)
 assert abs((p['target-heterobond']+p['other-hopping'])/p['hopping']-1)<1e-10
save_json(OUT/'cpu-acceptance.json',{'official_full_DTR_max_relative_error':max(errors),'R_squared_partition_max_relative_error':maxadd,'models':24,'directional_scores':192})
for mat in ('CrI3','NiBr2'):
 print(mat)
 ps=rows(OUT/'partition-pairs.csv')
 for pair in dict.fromkeys(r['pair'] for r in ps if r['material']==mat):
  p={r['partition']:r for r in ps if r['pair']==pair and r['material']==mat}
  print(pair,'DTR%',p['full_canonical']['DTR_change_pct'],'onsite share',p['onsite']['share_of_full_delta_R_squared'],'hopping share',p['hopping']['share_of_full_delta_R_squared'],'target heterobond share',p['target-heterobond']['share_of_full_delta_R_squared'])
