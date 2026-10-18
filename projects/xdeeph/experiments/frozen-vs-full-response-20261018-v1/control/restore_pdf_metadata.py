"""Recover exact original PDFs only when historical SHA256 proves the bytes."""
from pathlib import Path
import json,re,hashlib,shutil
E=Path('/share/lws/projects/xdeeph/experiments/frozen-vs-full-response-20261018-v1');C=E/'control';old=E.parent/'cri3-nanotube-bands-paper-20261016-v1';stage=C/'incident-pdf-restoration';stage.mkdir(exist_ok=True);rows=json.loads((C/'old-derived-hash-comparison.json').read_text());recovered=[]
for row in rows:
 if row['matches'] or not row['name'].endswith('.pdf'):continue
 target=old/row['name'];data=target.read_bytes();assert hashlib.sha256(data).hexdigest()==row['current'];m=re.search(rb'/CreationDate \((D:[^)]*)\)',data);assert m
 prefix,suffix=data[:m.start(1)],data[m.end(1):];hp=hashlib.sha256(prefix);found=None
 for sec in range(24*3600):
  hh,ss=divmod(sec,3600);mm,ss=divmod(ss,60);date=f"D:20261016{hh:02}{mm:02}{ss:02}+08'00'".encode();h=hp.copy();h.update(date);h.update(suffix)
  if h.hexdigest()==row['original']:found=prefix+date+suffix;break
 if found is None:raise RuntimeError('No exact historical hash match; original not touched: '+str(target))
 path=stage/row['name'];path.write_bytes(found);assert hashlib.sha256(path.read_bytes()).hexdigest()==row['original'];recovered.append(dict(name=row['name'],original_sha256=row['original'],accidental_sha256=row['current'],creation_date=date.decode(),staged_path=str(path)));print('EXACT_SHA_RECOVERY',row['name'],date.decode(),flush=True)
# Apply only after all five have cryptographic equality to the Oct 16 records.
assert len(recovered)==5
for row in recovered:
 target=old/row['name'];assert hashlib.sha256(target.read_bytes()).hexdigest()==row['accidental_sha256'];shutil.copy2(target,stage/(row['name']+'.accidental'));shutil.copy2(row['staged_path'],target);assert hashlib.sha256(target.read_bytes()).hexdigest()==row['original_sha256']
(C/'pdf-restoration.json').write_text(json.dumps(dict(done=True,all_five_exact_original_SHA256=True,source_hash_manifest=str(C/'old-derived-original-hashes.txt'),files=recovered),indent=2)+'\n')
