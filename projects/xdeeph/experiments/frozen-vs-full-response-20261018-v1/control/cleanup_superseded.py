"""Remove only this experiment's interrupted node-local task copy after recovery."""
from response_core import *
from amendment_protection import approved_amendment
import shutil
original=Path(sys.argv[1]);replacement=Path(sys.argv[2]);receipt=json.loads((original/'run/receipt.json').read_text());scratch=Path(receipt['scratch']);assert original.is_relative_to(E/'pilot') and replacement.is_relative_to(E/'pilot-recovery');assert json.loads((replacement/'completion.json').read_text())['done'];stats=replacement/'statistics.json';assert stats.stat().st_size>0;assert scratch.parent==Path('/tmp') and scratch.name.startswith('storage-slim-') and not scratch.is_symlink();assert (scratch/'.owned-task').is_file();assert receipt['hostname']==__import__('socket').gethostname()
protection=dict(receipt.get('source_hashes',{}));protection.update(json.loads((original/'protection/sha256-before.json').read_text()))
authorized={q:dict(original=h,amended=sha(q)) for q,h in protection.items() if approved_amendment(q,h)}
for q in authorized:protection[q]=authorized[q]['amended']
p.slim.verify(protection);save(original/'cleanup-authorized-amendment.json',authorized)
items=[]
for q in (scratch/'outputs').rglob('*.h5'):
 assert q.resolve().is_relative_to(scratch);items.append(dict(path=str(q),bytes=q.stat().st_size,sha256=sha(q)))
assert items
plan=dict(original_root=str(original),replacement_statistics=str(stats),replacement_statistics_sha256=sha(stats),scratch=str(scratch),raw=items,only_current_experiment_owned_scratch=True)
save(original/'superseded-raw-deletion-plan.json',plan)
for directory,ds,fs in os.walk(scratch,followlinks=False):
 for name in ds+fs:
  q=Path(directory,name)
  if not q.is_symlink():assert q.resolve().is_relative_to(scratch)
assert shutil.rmtree.avoids_symlink_attacks;shutil.rmtree(scratch);save(original/'superseded-cleanup.json',dict(done=not scratch.exists(),deletion_plan=str(original/'superseded-raw-deletion-plan.json'),raw_files=len(items)))
