"""Validate completed memory pilots against final old rows, including late-flushed rows."""
import json,csv,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[3];F=E/'control/repair-v2';certificates={}
for mid in ['NiBr2-G160-short','CrI3-G160-short-seed42']:
 d=E/'memory-pilot'/mid;state=json.loads((d/'completion.json').read_text());rows=list(csv.DictReader((d/'rows.csv').open()));old=list(csv.DictReader((E/'full'/mid/'rows.csv').open()));fields=['model','structure_id','shape','reference_source','batch'];key=lambda v:tuple(v[k] for k in fields);prior={key(v):v for v in old};checks=[]
 assert len(rows)==10 and sum(v['batch']=='k8' and v['shape']=='d33' for v in rows)==8
 for v in rows:
  if key(v) in prior:
   p=prior[key(v)];dh=abs(float(v['H_relative_Frobenius'])-float(p['H_relative_Frobenius']));dm=abs(float(v['hopping_MAE_u_eV'])-float(p['hopping_MAE_u_eV']))*1e-6;checks.append(dict(key=key(v),H_relative_difference_delta=dh,hopping_delta_eV=dm,passed=dh<=1e-12 and dm<=1e-12))
 assert len(checks)>=2 and all(v['passed'] for v in checks),checks
 assert state['passed'] or state['error']=='AssertionError([])',state
 assert state['sha256_unchanged'] and state['repair_sha256_unchanged'] and state['peak_process_tree_RSS_bytes']<100*2**30
 before=json.loads((d/'repair-sha256-before.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in before.items())
 for tag in ['gold-native','000-a-k8','001-a-k2']:
  receipt=json.loads((d/(tag+'-receipt.json')).read_text());assert receipt['runtime']['success'] and receipt['runtime']['x64'] and all('cpu' in v.lower() for v in receipt['runtime']['devices'])
 certificates[mid]=dict(passed=True,original_completion=state,checks=checks,explanation='Compare against final old rows. CrI3 old k2 rows were flushed after pilot snapshot; no numerical rerun or result edits.')
(F/'pilot-certificates.json').write_text(json.dumps(certificates,indent=2));print(json.dumps({k:dict(passed=v['passed'],peak_GiB=v['original_completion']['peak_process_tree_RSS_bytes']/2**30,max_H_delta=max(c['H_relative_difference_delta'] for c in v['checks'])) for k,v in certificates.items()},indent=2))
