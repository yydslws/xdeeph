"""Account explicitly for the user-authorized append to predeclared.md."""
from response_core import *
def approved_amendment(path,old_hash):
 if Path(path)!=C/'predeclared.md' or not (C/'predeclared-amendment.json').exists():return False
 d=json.loads((C/'predeclared-amendment.json').read_text());original=Path(d['original_copy']).read_bytes();now=Path(path).read_bytes()
 return old_hash==d['original_sha256'] and hashlib.sha256(original).hexdigest()==old_hash and now.startswith(original) and sha(path)==d['amended_sha256']
def source_audit(before):
 after={q:sha(q) for q in before};authorized=[q for q,h in before.items() if after[q]!=h and approved_amendment(q,h)];unexpected=[q for q,h in before.items() if after[q]!=h and q not in authorized]
 return after,authorized,unexpected
