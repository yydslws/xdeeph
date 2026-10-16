from pathlib import Path
import hashlib, json, time, resource, os, socket
O=Path(__file__).resolve().parent
t=time.monotonic()
before=json.loads((O/'sha256-before.json').read_text())
after={}
for name in before:
 p=Path(name);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 after[name]={'sha256':h.hexdigest(),'bytes':p.stat().st_size}
(O/'sha256-final.json').write_text(json.dumps(after,indent=2))
v={'unchanged':before==after,'files':len(before),'seconds':time.monotonic()-t,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'node':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID')}
(O/'protection-verification.json').write_text(json.dumps(v,indent=2))
print(json.dumps(v),flush=True)
assert v['unchanged']
