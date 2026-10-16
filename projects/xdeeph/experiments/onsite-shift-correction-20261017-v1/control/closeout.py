import os,sys,json,hashlib,subprocess
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
sys.path[:0]=[str(C/'deps'),str(C),str(R/'code')]
from pipeline import slim,load,save,budget
# Complete source protection before claiming completion. Never hash mutable
# HANDOFF/current.md touched by the separately authorized documentation task.
paths=set()
for p in E.rglob('sha256-before.json'):
 if 'deps' not in p.parts:
  v=load(p)
  for source,expected in v.items():
   actual=slim.sha(source)
   if actual!=expected:raise RuntimeError(('protected input changed',source))
   paths.add(source)
p=E/'pilot/receipt.json'
if p.exists():
 for source,expected in load(p).get('source_hashes',{}).items():
  # Owned scratch graph is intentionally removed after successful statistics.
  if str(source).startswith('/tmp/') :continue
  assert slim.sha(source)==expected,source;paths.add(source)
save(C/'sha256-final-verification.json',dict(all_unchanged=True,files_checked=len(paths),files=sorted(paths)))
import finalize
exitcode=finalize.main()
v=load(E/'completion.json');v.update(protection_all_unchanged=True,protected_files=len(paths),share_bytes=budget());save(E/'completion.json',v)

raise SystemExit(exitcode)
