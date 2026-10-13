import sys,os,zipfile,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import workflow as w
import numpy as np,h5py
C=w.C;E=w.E;dest=E/'pilot';receipt=w.load(dest/'receipt.json');w.save(C/'pilot-first-finalization-failure.json',receipt)
source=Path(receipt['failed_copy']);graph=next((source/'generated/graph').glob('*.npz'));records=receipt['manifest']['records'];deleted=[]
with zipfile.ZipFile(graph) as g:
 for i,r in enumerate(records):
  p=dest/(r['state_id']+'.npz')
  with np.load(p) as z:values={k:z[k] for k in z.files};onsite=values['onsite'].copy()
  values['magmom']=w.npy(g,f'{i}:magmom.npy');values['unit']=np.array('meV');np.savez_compressed(p,**values)
  w.st.validate_statistics(p)
  # Compare EACH copied, freshly generated raw onsite before deleting that task's temporary full prediction.
  hp=next((source/'outputs').rglob(r['state_id']+'/hamiltonian_pred.h5'))
  with h5py.File(hp,'r') as h:
   pairs=h['atom_pairs'][:];edge=int(np.flatnonzero((pairs[:,:3]==0).all(1)&(pairs[:,3]==0)&(pairs[:,4]==0))[0]);a,b=h['chunk_boundaries'][edge:edge+2];block=np.asarray(h['entries'][int(a):int(b)]).reshape(h['chunk_shapes'][edge]);assert np.array_equal(block,onsite)
  deleted.append(dict(path=str(hp),bytes=hp.stat().st_size,sha256=w.st.sha(hp),point=r['state_id'],reason='this task new temporary inference; complete onsite npz verified exact; no old data'))
w.write(C/'pilot-temporary-raw-cleanup.csv',deleted)
for r in deleted:Path(r['path']).unlink()
# Finish original scratch lifecycle on its original node. Persistent model/checkpoint copies in failed/pilot stay protected.
t=w.st.Task.__new__(w.st.Task);t.id='pilot';t.dest=dest;t.scratch=Path(receipt['scratch']);t.token=(t.scratch/'.owned-task').read_text();t.hashes=receipt['source_hashes'];t.receipt=receipt;t.policy=receipt['storage_policy'];t.model_id='pilot'
t.receipt['finalization_recovered']=True;t.receipt['temporary_raw_copy_cleanup_csv']=str(C/'pilot-temporary-raw-cleanup.csv');t.finish()
p=w.load(C/'pilot-check.json');p.update(stats_only_finalization_passed=True,native_unit='meV',metadata_recovered_from_exact_preserved_input=True);w.save(C/'pilot-check.json',p)
print('PILOT PASS AND FINALIZED',json.dumps(p))
