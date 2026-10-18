# Finish the already-computed task if its optional empty energy array was rejected.
# No inference and no scientific source mutation.
from ref_tasklib import *
import platform
from worker import LocalTask,slim
for name in ['NiBr2-G96-long','NiBr2-G96-long-seed43']:
 d=E/'full'/name;r=json.loads((d/'receipt.json').read_text())
 if r['status']=='done':continue
 assert r['status']=='failed' and r['reason']=='AssertionError()',r['reason']
 assert r['hostname']==platform.node()
 with np.load(d/'references.npz') as a:values={k:a[k].copy() for k in a.files}
 assert values['c'].shape==(300,4) and values['total'].shape==(300,) and values['raw_valence_energy'].size==0
 del values['raw_valence_energy'];values['energy_source']=np.array('not_recomputed_full_stage_uses_saved_v2')
 np.savez_compressed(d/'references.npz',**values)
 t=LocalTask.__new__(LocalTask);t.dest=d;t.scratch=Path(r['scratch']);t.token=(t.scratch/'.owned-task').read_text();t.receipt=r;t.hashes=r['source_hashes'];t.policy=r['storage_policy'];t.model_id=name
 with t:
  t.receipt['status']='running';t.receipt['statistics_validation_repair']='Removed unused empty optional raw_valence_energy array; saved-v2 energies used by analysis. No reinference.';t.finish()
 print('FINISHED',name,flush=True)
save(C/'recovery-finished.json',dict(done=True,inference=False,reason='empty optional energy array removed after full projections computed'))
