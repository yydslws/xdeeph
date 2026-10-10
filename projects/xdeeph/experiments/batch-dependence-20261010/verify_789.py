from pathlib import Path
import json,sys,hashlib
O=Path(__file__).resolve().parent
before=json.loads((O/'T789-protected-before.json').read_text());checked=0;changed=[];missing=[]
for path,expected in before.items():
 p=Path(path)
 if any(part in ('jax-cache','.jax_jit_cache') for part in p.parts):continue
 if not p.is_file():missing.append(path);continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  while block:=f.read(8*1024*1024):h.update(block)
 if h.hexdigest()!=expected:changed.append(path)
 checked+=1
result={'checked_protected_files':checked,'changed':changed,'missing':missing,'excluded':'JAX compilation cache; not scientific results','HANDOFF_unchanged':str(O.parents[1]/'HANDOFF.md') not in changed,'checkpoint_files_unchanged':not any('/checkpoints/' in x for x in changed+missing)}
with (O/'T789-protected-verification.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result));assert not changed and not missing
