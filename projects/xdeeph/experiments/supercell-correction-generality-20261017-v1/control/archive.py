"""Lossless exact-byte audit storage with an experiment-wide hard quota."""
import os,lzma,fcntl,json,shutil,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';LIMIT=20*2**30
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def archive(p,target):
 target.parent.mkdir(parents=True,exist_ok=True);n=p.stat().st_size;token=f'{os.uname().nodename}-{os.getpid()}';reg=C/'audit-reservations.json'
 with (C/'audit-quota.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);reservations=json.loads(reg.read_text()) if reg.exists() else {};used=sum(x.stat().st_size for x in E.rglob('*') if x.is_file());assert used+sum(reservations.values())+n<LIMIT,('audit quota',used,n,reservations);reservations[token]=n;reg.write_text(json.dumps(reservations))
 try:
  rawhash=sha(p)
  with p.open('rb') as src,lzma.open(target,'wb',filters=[dict(id=lzma.FILTER_LZMA2,preset=1,dict_size=1<<26)]) as dst:shutil.copyfileobj(src,dst)
  h=hashlib.sha256()
  with lzma.open(target,'rb') as src:
   for b in iter(lambda:src.read(8*2**20),b''):h.update(b)
  assert h.hexdigest()==rawhash,'lossless archive roundtrip'
  return dict(path=str(target),raw_sha256=rawhash,compressed_sha256=sha(target),raw_bytes=n,compressed_bytes=target.stat().st_size,compression='xz LZMA2 preset1 dictionary64MiB',roundtrip_verified=True)
 finally:
  with (C/'audit-quota.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);reservations=json.loads(reg.read_text());reservations.pop(token,None);reg.write_text(json.dumps(reservations))
def migrate(model):
 root=E/'audit'/model;manifest=[]
 for p in root.glob('*.h5'):
  target=root/'pilot'/p.with_suffix('.h5.xz').name;entry=archive(p,target);entry['deleted_original']=str(p);manifest.append(entry);(root/'pilot-archive-manifest.json').write_text(json.dumps(manifest,indent=2));p.unlink()
