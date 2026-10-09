from audit_support import *
from datetime import datetime
from zoneinfo import ZoneInfo
hashes=load(C/'protected-sources.json');fail=[]
for i,(p,h) in enumerate(hashes.items()):
    if sha(p)!=h:fail.append(p)
    if i%20==0:print('protected hashes',i,'/',len(hashes),flush=True)
assert not fail,fail
save(OUT/'source-integrity.json',dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),protected_files=len(hashes),all_hashes_unchanged=True,HANDOFF_unchanged=True,old_results_unchanged=True,source_graph_unchanged=True,models_and_split_unchanged=True,failures=fail))
print('all protected hashes unchanged',len(hashes),flush=True)
