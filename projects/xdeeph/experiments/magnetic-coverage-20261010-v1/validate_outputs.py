import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,pickle
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O/'deps'))
import pandas as pd,numpy as np
x=pd.read_csv(O/'coverage-directions.csv',dtype={'structure_id':str});c=pd.read_csv(O/'correlation.csv');g=pd.read_csv(O/'groups.csv')
keys=['material','protocol','model','structure_id','atom','direction'];assert not x.duplicated(keys).any();assert np.isfinite(x[['R','S','DTR','short_R','R_ratio']]).all().all();assert (x[['R','S','DTR','short_R','R_ratio']]>0).all().all()
rows=[]
for (mat,proto,model),h in x.groupby(['material','protocol','model']):
 expect=640 if (mat,proto)==('CrI3','wide') else 720 if proto=='wide' else 8;assert len(h)==expect
 rows.append(dict(material=mat,protocol=proto,model=model,directions=len(h)))
assert c[c.protocol!='wide'].CI95_low.isna().all()
with open(O/'geometry-stage.pkl','rb') as f:state=pickle.load(f)
for mat,dd in state['sources'].items():
 elements={int(v['x'][a]) for v in dd.values() for a in v['active']};assert len(elements)==1,(mat,elements)
for kind in ['single','absolute','relative']:
 for k in [10,30,100]:
  assert x[f'{kind}_k{k}_fraction'].between(0,1+1e-10).all()
p=json.loads((O/'preservation-check.json').read_text());assert p['all_unchanged']
report=dict(all_checks_passed=True,result_rows=len(x),model_protocol_counts=rows,pair_direction_counts=x[x.stage=='long'].groupby(['material','protocol']).size().to_dict().__str__(),protected_files=p['protected_files'],max_rotation_degrees=x.groupby(['material','protocol']).max_rotation_deg.max().to_dict().__str__())
(O/'output-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
