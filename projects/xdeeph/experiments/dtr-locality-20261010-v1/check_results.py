import csv,json,math
from pathlib import Path
from collections import defaultdict
O=Path(__file__).resolve().parent
rr=list(csv.DictReader((O/'layers-directions.csv').open()));groups=defaultdict(list)
for r in rr:groups[tuple(r[k] for k in ('dataset','material','run_id','structure_id','direction','distance'))].append(r)
conservation=[];direction_closure=[]
for k,a in groups.items():
 r=a[0];R2=sum(float(x['R_squared']) for x in a);q=sum(float(x['q']) for x in a)
 eR=abs(R2-float(r['full_R_squared']))/max(float(r['full_R_squared']),1e-300);eq=abs(q-float(r['full_DTR'])**2)/max(float(r['full_DTR'])**2,1e-300)
 assert eR<1e-10 and eq<1e-10,(k,eR,eq)
 conservation.append({'key':list(k),'relative_R_squared_error':eR,'relative_q_error':eq,'minimum_elements':min(int(x['elements']) for x in a if x['layer']!='onsite')})
 if k[2].endswith('-long'):continue
 kb=tuple(v+'-long' if i==2 else v for i,v in enumerate(k))
 if kb not in groups:continue
 b={x['layer']:x for x in groups[kb]};D1=float(r['full_DTR']);D2=float(next(iter(b.values()))['full_DTR']);c=sum((float(b[x['layer']]['q'])-float(x['q']))/(D1+D2) for x in a);err=c-(D2-D1)
 assert abs(err)<1e-12,(k,err)
 direction_closure.append({'key':list(k),'closure_absolute_error':err})
gm=list(csv.DictReader((O/'global-mode.csv').open()))
assert all(-1e-10<=float(r['sv1_response_energy_fraction'])<=1+1e-10 and -1e-10<=float(r['sv1_explained_R_squared_fraction'])<=1+1e-8 for r in gm)
out={'passed':True,'conservation_checks':len(conservation),'direction_contribution_checks':len(direction_closure),'maximum_R_squared_conservation_relative_error':max(x['relative_R_squared_error'] for x in conservation),'maximum_direction_contribution_absolute_error':max(abs(x['closure_absolute_error']) for x in direction_closure),'minimum_hopping_shell_elements':min(x['minimum_elements'] for x in conservation),'conservation':conservation,'direction_contributions':direction_closure}
(O/'analysis-checks.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('conservation','direction_contributions')})
