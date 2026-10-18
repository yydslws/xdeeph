"""Finalize existing sampled statistics without recomputing energies."""
from response_core import *
import socket,shutil
fix=json.loads((C/'sampled-receipt-fix.json').read_text());roots=json.loads(Path(sys.argv[1]).read_text());finished=[]
for name in roots:
 root=Path(name);receiptpath=root/'run/receipt.json';receipt=json.loads(receiptpath.read_text());assert root.is_relative_to(E/'pairs-500')
 if (root/'completion.json').exists():continue
 assert receipt.get('reason')=="AssertionError('Incomplete receipt: refuse cleanup')";assert receipt['hostname']==socket.gethostname();scratch=Path(receipt['scratch']);assert scratch.parent==Path('/tmp') and not scratch.is_symlink() and (scratch/'.owned-task').is_file();data=json.loads((root/'statistics.json').read_text());p.slim.validate_statistics(root/'statistics.json');save(root/'original-receipt-failure.json',receipt)
 hashes=receipt['source_hashes'];q=fix['path']
 if q in hashes and hashes[q]!=sha(q):
  assert hashes[q]==fix['before_sha256'] and sha(q)==fix['after_sha256'];receipt['authorized_receipt_code_fix']=fix;hashes[q]=sha(q)
 receipt['manifest']=dict(records=[dict(state_id=data['id1'],source_id=data['id1'],kind='sampled_response_endpoint')]);shutil.copy2(root/'statistics.json',root/'run/statistics.json');t=object.__new__(p.slim.Task);t.id=receipt['task_id'];t.dest=root/'run';t.scratch=scratch;t.token=(scratch/'.owned-task').read_text();t.receipt=receipt;t.hashes=hashes;t.model_id=receipt['model_id'];t.policy=receipt['storage_policy'];t.finish();save(root/'completion.json',dict(done=True,raw_deleted=True,stage=data['stage'],pairs=len(data['partners']),receipt_recovered=True,numerical_recomputation=False));save(root/'protection/sha256-after.json',dict(all_sources_verified=True,receipt_fix=fix,files=hashes));finished.append(str(root))
save(C/('sampled-receipts-recovered-'+os.environ['SLURM_JOB_ID']+'.json'),dict(roots=finished))
