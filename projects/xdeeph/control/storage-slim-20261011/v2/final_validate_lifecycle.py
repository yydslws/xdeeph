import sys,json
from pathlib import Path
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
import h5py,numpy as np
from storage_slim import Task,sha,save
protected=B/'final-failure-fixture';protected.mkdir();p=protected/'keep.txt';p.write_text('protected external source\n');before=sha(p)
try:
 with Task('final-intentional-statistics-failure',B/'final-lifecycle-failure',peak_bytes=2**20) as t:
  (t.scratch/'external').symlink_to(protected,target_is_directory=True)
  d=t.scratch/'outputs/state';d.mkdir(parents=True)
  with h5py.File(d/'hamiltonian_pred.h5','x') as f:f['entries']=np.array([1+2j],np.complex128)
  raw=sha(d/'hamiltonian_pred.h5');scratch=t.scratch
  (t.dest/'metric.csv').write_text('DTR\nnan\n')
  t.finish()
except AssertionError as e:reason=str(e)
else:raise AssertionError('nonfinite statistics accepted')
r=json.loads((B/'final-lifecycle-failure/receipt.json').read_text());f=Path(r['failed_copy'])/'outputs/state/hamiltonian_pred.h5'
assert r['status']=='failed' and scratch.exists() and f.exists() and sha(f)==raw and sha(p)==before
save(B/'final-lifecycle-validation.json',dict(done=True,reason=reason,failed_marked=True,raw_sha256=raw,persistent_copy=str(f),local_scratch=str(scratch),external_source_unchanged=True))
print('EXPECTED_STATISTICS_FAILURE_PRESERVED')
