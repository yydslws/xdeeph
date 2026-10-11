"""Run only after pilot job has ended; never mutate a live job's dependencies."""
import json
from pathlib import Path
B=Path(__file__).resolve().parent
assert (B/'pilot-compact-recomputed.json').exists()
p=B/'storage_slim.py';s=p.read_text().replace('peak_bytes=12*2**30,model_id=None):','peak_bytes=12*2**30,model_id=None,storage_mode=None,storage_models=None,storage_structures=None):')
s=s.replace("  self.policy=POLICY.copy();self.model_id=model_id or task_id", "  self.policy=POLICY.copy();self.model_id=model_id or task_id\n  if storage_mode is not None:self.policy=dict(mode=storage_mode,models=list(storage_models or []),structures=list(storage_structures or []))\n  validate_policy(self.policy)")
s=s.replace("p.name in ['summary.json','completion.json']", "p.suffix=='.json' and p.name!='receipt.json'")
# Validation-only structures in checkpoint manifests must also be eligible for explicit audit.
s=s.replace("present={r.get('source_id',r.get('structure_id',r['state_id'])) for r in self.receipt['manifest']['records']}","present={str(r.get('source_id',r.get('structure_id',r['state_id']))) for r in self.receipt['manifest']['records']}")
s += '''

def validate_policy(policy):
 assert policy['mode'] in {'stats-only','compact','audit'}
 for v in policy['models']+policy['structures']:
  assert isinstance(v,str) and v and v.lower() not in {'all','全部'} and not any(c in v for c in '*?[]'),'Explicit IDs required'
 if policy['mode']=='stats-only':assert not policy['models'] and not policy['structures']
 else:assert policy['models'] and policy['structures']
 if policy['mode']=='audit':assert len(policy['models'])==len(policy['structures'])==1
'''
p.write_text(s)
p=B/'checkpoint-task-slim.py';s=p.read_text();s=s.replace("model_id=p['label']","model_id=p['label']+'@epoch'+str(p['epoch'])")
s=s.replace("audit_sid('CrI3',sids)","audit_sid('CrI3',list(dict.fromkeys(sids+plan['Cr_validation'])))")
s=s.replace("records=rec)","records=archive_records)")
p.write_text(s)
p=B/'submit.py';s=p.read_text().replace("model=point['label']","model=point['label']+'@epoch'+str(point['epoch'])");p.write_text(s)
p=B/'README.md';s=p.read_text().replace("模型 ID 是 point 的 label", "模型 ID 是 point 的 label 加 @epoch 和 epoch 数字，例如 CrI3-G128-long-seed43@epoch139")
p.write_text(s)
sizes=json.loads((B/'measured-sizes.json').read_text())
for mat in ['CrI3','NiBr2']:
 receipt=json.loads((B/'pilot'/mat/'receipt.json').read_text());sizes[mat]['raw_bytes']=sum(x['bytes'] for x in receipt['raw'])
(B/'measured-sizes.json').write_text(json.dumps(sizes,indent=2)+'\n')
