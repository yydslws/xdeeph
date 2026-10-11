import csv,json
from pathlib import Path
from collections import defaultdict
B=Path(__file__).resolve().parent
rows=[];groups=defaultdict(lambda:dict(bytes=0,allocated=0,files=0,modified_after=0))
for name in ['since-cleanup-files.txt','since-cleanup-experiments.txt']:
 for l in (B/name).read_text().splitlines():
  a=l.split(' ',5)
  if len(a)!=6:continue
  size,blocks,mtime,ctime,nlink,p=a;size=int(size);blocks=int(blocks)*512
  if 'control/storage-slim-20261011' in p:continue
  parts=Path(p).parts
  group='/'.join(parts[:2] if parts[0]=='experiments' else parts[:3])
  d=groups[group];d['bytes']+=size;d['allocated']+=blocks;d['files']+=1
  if float(mtime)>1791616503:d['modified_after']+=size
for group,d in sorted(groups.items(),key=lambda x:-x[1]['allocated']):rows.append(dict(path=group,size_GiB=d['allocated']/2**30,file_count=d['files'],mtime_after_GiB=d['modified_after']/2**30,ctime_after_bytes=d['bytes']))
with (B/'growth-since-cleanup.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(B/'growth-since-cleanup.json').write_text(json.dumps(dict(groups=groups,total_allocated_GiB=sum(x['allocated'] for x in groups.values())/2**30,total_logical_GiB=sum(x['bytes'] for x in groups.values())/2**30,excluded='this storage-slim task; ctime identifies copies preserving original mtime; current bytes are an upper bound, not exact growth of overwritten files'),indent=2,ensure_ascii=False))
print([(r['path'],round(r['size_GiB'],2)) for r in rows[:12]])
