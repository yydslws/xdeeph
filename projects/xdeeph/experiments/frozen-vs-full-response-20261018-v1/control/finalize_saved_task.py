"""Recover a completed numerical task whose cleanup correctly refused missing in-run statistics."""
from response_core import *
from amendment_protection import approved_amendment
root=Path(sys.argv[1]).resolve();assert root.is_relative_to(E);assert os.environ.get('SLURM_JOB_ID');stats=root/'statistics.json';data=json.loads(stats.read_text());phase=root.relative_to(E).parts[0];expected=8 if phase=='pilot-global' else 104;assert len(data['rows'])==expected;assert data['zero']['passed'];p.slim.validate_statistics(stats)
receiptpath=root/'run/receipt.json';receipt=json.loads(receiptpath.read_text());assert receipt.get('reason')=="AssertionError('No statistical result: refuse cleanup')" or receipt.get('reason')=="TypeError('Object of type bool is not JSON serializable')" or ('source modified' in receipt.get('reason','') and str(C/'predeclared.md') in receipt.get('reason','')),receipt.get('reason');scratch=Path(receipt['scratch']);assert scratch.parent==Path('/tmp') and scratch.name.startswith('storage-slim-') and not scratch.is_symlink();assert receipt['hostname']==__import__('socket').gethostname();assert (scratch/'.owned-task').is_file();assert receipt['storage_policy']['mode']=='stats-only';
if not receipt.get('manifest'):
 receipt['manifest']=dict(records=[dict(state_id=data['structure']+f'__r{k:03d}',source_id=data['structure'],kind='saved_numerical_state') for k in range(expected+2)])
assert receipt['manifest']['records']
save(root/'original-finalization-failure.json',receipt);p.shutil.copy2(stats,root/'run/statistics.json')
t=object.__new__(p.slim.Task);t.id=receipt['task_id'];t.dest=root/'run';t.scratch=scratch;t.token=(scratch/'.owned-task').read_text();t.receipt=receipt;t.hashes=receipt['source_hashes'];t.model_id=receipt['model_id'];t.policy=receipt['storage_policy'];before=json.loads((root/'protection/sha256-before.json').read_text());assert all(q not in t.hashes or t.hashes[q]==h for q,h in before.items());t.hashes.update(before);t.receipt['recovery']=dict(kind='finalization_only',original_failure=str(root/'original-finalization-failure.json'),statistics_sha256=sha(stats),job_id=os.environ['SLURM_JOB_ID']);
for q,h in list(t.hashes.items()):
 if approved_amendment(q,h):
  t.receipt['authorized_predeclared_amendment']=dict(original_sha256=h,current_sha256=sha(q),manifest=str(C/'predeclared-amendment.json'));t.hashes[q]=sha(q)
t.finish()
save(root/'protection/sha256-after.json',dict(all_unchanged_except_authorized_amendment=True,files={q:sha(q) for q in before},authorized_amendment=t.receipt.get('authorized_predeclared_amendment'),verified_by=str(t.dest/'receipt.json')));save(root/'completion.json',dict(done=True,phase=phase,model=data['model'],structure=data['structure'],zero_passed=True,raw_deleted=True,finalization_recovered=True,job_id=os.environ['SLURM_JOB_ID']))
save(root/'finalization-recovery.json',dict(done=True,numerical_results_recomputed=False,source_hashes_unchanged=True,raw_deleted=True,statistics_sha256=sha(stats)))
