from pathlib import Path
import json,fcntl
C=Path('/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control')
r=json.loads((C/'resubmission-20261014.json').read_text());ids=set(r['cancelled_actual_job_ids']);deleted=[]
root=Path('/tmp/onsite-weighted-20261013-space')
if root.exists():
 for p in root.glob('*.json'):
  if p.name.split('-')[0] not in ids:continue
  with p.open() as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   assert p.stat().st_size==0, str(p)+' nonempty: preserve'
   p.unlink();deleted.append(str(p))
# Cancelled tasks never obtained permission: no metrics receipt/scratch was created.
print(json.dumps(dict(deleted_empty_registrations=deleted,scratch_cleanup='none: all cancelled points lacked metrics receipt and never obtained admission'),indent=2))
