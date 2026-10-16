from pathlib import Path
import json,hashlib,time,os,csv
from collections import defaultdict
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
models=json.loads((B/'model-files.json').read_text());deps=json.loads((B/'dependency-paths.json').read_text());idx=defaultdict(set)
def orig(m):
 return m.startswith(str(R/'checkpoints')+'/') or m.startswith(str(R/'runs')+'/') or (m.startswith(str(R/'control')+'/') and '/outputs/' in m and any(x in m for x in ['/training/','/seed-fresh-','/seed-resumption-','/extra-training/']))
sources={m:fs for m,fs in models.items() if orig(m)}
for m,fs in sources.items():
 for p,size,*_ in fs:idx[(str(Path(p).relative_to(m)),size)].add(m)
cache={};details=[];result=[];readbytes=0
def sha(p):
 global readbytes
 st=os.stat(p);key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
 if key in cache:return cache[key]
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk);readbytes+=len(chunk)
 after=os.stat(p)
 if (after.st_size,after.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):raise ValueError('file changed during hashing')
 cache[key]=h.hexdigest();return cache[key]
for m,fs in sorted(models.items()):
 if orig(m) or '/experiments/cri3-exchange-j-20261016-v1/' in m:continue
 # Original training outputs inside historical evaluations are protected, not assumed copies.
 if '/outputs/' in m and '/runtime-model' not in m and '/points/' not in m:
  result.append(dict(copy=m,status='原始训练输出/来源不明，不能删',original='',files=len(fs),bytes=sum(f[1] for f in fs)));continue
 poss=None
 for p,size,*_ in fs:
  found=idx.get((str(Path(p).relative_to(m)),size),set());poss=found if poss is None else poss&found
  if not poss:break
 row=dict(copy=m,status='未找到完整匹配的原件',original='',files=len(fs),bytes=sum(f[1] for f in fs))
 for source in sorted(poss or []):
  # Active mutable training directory is never used as a deduplication source.
  if 'nibr2-double-long' in source:continue
  same=True;part=[]
  try:
   for p,size,*_ in fs:
    original=str(Path(source)/Path(p).relative_to(m));a=sha(p);b=sha(original);equal=a==b
    part.append(dict(copy=p,original=original,sha256_copy=a,sha256_original=b,equal=equal,bytes=size));same &= equal
    if not equal:break
  except (OSError,ValueError) as e:row['error']=str(e);same=False
  details+=part
  if same:row.update(status='params/states全部逐文件SHA256相同；配置另行保留',original=source);break
 result.append(row)
 if len(result)%20==0:print('models',len(result),'read GiB',round(readbytes/2**30,2),flush=True)
 (B/'model-hash-progress.json').write_text(json.dumps(result,ensure_ascii=False))
(B/'model-copy-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with (B/'model-sha256.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['copy','original','sha256_copy','sha256_original','equal','bytes']);w.writeheader();w.writerows(details)
print('DONE models',len(result),'verified',sum('全部' in r['status'] for r in result),'read GiB',round(readbytes/2**30,2),flush=True)
