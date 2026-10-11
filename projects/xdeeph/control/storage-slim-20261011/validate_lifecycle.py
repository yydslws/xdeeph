"""Verify external symlinks survive new-task cleanup; failed raw remains."""
import os,sys,json
from pathlib import Path
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
import numpy as np
from storage_slim import Task,sha,save
protected=B/'lifecycle-fixture';protected.mkdir(exist_ok=True);p=protected/'keep.txt';p.write_text('persistent source; never unlink through scratch symlink\n');h=sha(p)
with Task('lifecycle-success-v2',B/'lifecycle-success-v2',peak_bytes=2**20) as t:
 (t.scratch/'outside').symlink_to(protected,target_is_directory=True)
 (t.scratch/'new.h5').write_bytes(b'newly generated disposable test output')
 d=t.dest/'compact';d.mkdir();np.savez_compressed(d/'fixture.npz',data=np.array([[1+2j]],np.complex128));t.receipt['compact']=[dict(path=str(d/'fixture.npz'),sha256=sha(d/'fixture.npz'),bytes=(d/'fixture.npz').stat().st_size)]
 save(t.dest/'summary.json',dict(success=True));t.finish();success_scratch=t.scratch
assert p.exists() and sha(p)==h and not success_scratch.exists()
failed_scratch=None
try:
 with Task('lifecycle-failure-v2',B/'lifecycle-failure-v2',peak_bytes=2**20) as t:
  (t.scratch/'outside').symlink_to(protected,target_is_directory=True);out=t.scratch/'outputs'/'state';out.mkdir(parents=True);(out/'new.h5').write_bytes(b'new raw kept on failure');failed_scratch=t.scratch
  generated=t.scratch/'generated';generated.mkdir();(generated/'graph.txt').write_text('new input graph fixture')
  (t.scratch/'input-graph').symlink_to(generated,target_is_directory=True)
  raise AssertionError('intentional failure: preserve new raw')
except AssertionError:pass
r=json.loads((B/'lifecycle-failure-v2/receipt.json').read_text());assert failed_scratch.exists();assert (Path(r['failed_copy'])/'outputs/state/new.h5').exists();assert p.exists() and sha(p)==h
persisted=Path(r['failed_copy']);assert (persisted/'input-graph').resolve()==persisted/'generated';assert (persisted/'input-graph'/'graph.txt').read_text()=='new input graph fixture'
save(B/'lifecycle-validation.json',dict(done=True,external_source_unchanged=True,success_scratch_deleted=True,failure_local_scratch_preserved=str(failed_scratch),failure_persistent_copy=r['failed_copy'],reason='intentional safety-path validation; fixtures are kept, no existing files removed'))
print('LIFECYCLE_PASS')
