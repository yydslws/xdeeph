"""Unlink only individually verified files from the frozen, user-authorized manifest."""
import csv,json,os,stat,subprocess,time,hashlib,fcntl
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');C=Path(__file__).resolve().parent
P=R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot';J=P/'jobs'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
pre=json.loads((C/'preflight.json').read_text());assert pre['ready'] and pre['raw_files']==11700
pres=json.loads((C/'preservation.json').read_text());assert all(sha(p)==h for p,h in pres['before'].items())
rows=list(csv.DictReader((C/'deletion-manifest.csv').open()));assert len(rows)==11700
# Refresh scheduling state immediately before deletion; refuse any new unreviewed command.
current=subprocess.check_output(['scontrol','show','job','-o'],text=True);(C/'jobs-before-delete.txt').write_text(current)
import re
reviewed={r['Command'] for r in json.loads((C/'active-jobs.json').read_text())}
for line in current.splitlines():
 if not re.search(r'JobState=(RUNNING|PENDING)\b',line):continue
 m=re.search(r'\bCommand=([^ ]+)',line);assert m and m.group(1) in reviewed,('unreviewed active command',line)
 assert str(J) not in line,('direct active job reference',line)
# Append deletion list to permanent canonical cleanup ledger before the first unlink.
ledger=R/'control/cleanup/a-class-deletion-20261010.csv'
with ledger.open('a+',newline='') as f:
 fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);fields=next(csv.reader(f));assert fields==list(rows[0])
 f.seek(0,2);csv.DictWriter(f,fieldnames=fields).writerows(rows);f.flush();os.fsync(f.fileno())
dump(C/'manifest-registered.json',dict(ledger=str(ledger),manifest_sha256=sha(C/'deletion-manifest.csv'),files=len(rows),registered_before_deletion=True))
# Check every inode, mtime, size and allowed path before any deletion.
for row in rows:
 p=Path(row['path']);assert p.name=='hamiltonian_pred.h5' and p.is_relative_to(J)
 job=J/('seed'+row['model'].split('seed')[-1])/row['structure'];assert p.is_relative_to(job/'outputs')
 assert p.resolve()==p and not p.is_symlink();s=p.lstat();assert stat.S_ISREG(s.st_mode)
 for field,actual in [('device',s.st_dev),('inode',s.st_ino),('size_bytes',s.st_size),('mtime_ns',s.st_mtime_ns),('nlink',s.st_nlink)]:assert actual==int(row[field]),(p,field)
count=0;size=0;allocated=0;models={}
with (C/'execution.jsonl').open('x') as log:
 for model in sorted(set(r['model'] for r in rows)):
  group=[r for r in rows if r['model']==model];model_bytes=0;model_alloc=0
  for row in group:
   p=Path(row['path']);s=p.lstat();assert s.st_ino==int(row['inode']) and s.st_size==int(row['size_bytes']) and s.st_mtime_ns==int(row['mtime_ns'])
   p.unlink();assert not p.exists();count+=1;size+=s.st_size;allocated+=s.st_blocks*512;model_bytes+=s.st_size;model_alloc+=s.st_blocks*512
  models[model]=dict(files=len(group),bytes=model_bytes,allocated_bytes=model_alloc)
  log.write(json.dumps(dict(model=model,**models[model],timestamp=time.time(),df=subprocess.check_output(['df','-B1','/share'],text=True)))+'\n');log.flush();os.fsync(log.fileno())
  print('DELETED',model,len(group),model_bytes/2**30,'GiB',flush=True)
# No directory removal: logs/configs and empty output directories remain.
assert count==len(rows) and not list(J.rglob('hamiltonian_pred.h5'))
after={p:sha(p) for p in pres['before']};assert after==pres['before']
graph_after={}
for p in pres['input_graph_identity_before']:
 s=Path(p).stat();graph_after[p]=dict(size_bytes=s.st_size,device=s.st_dev,inode=s.st_ino,mtime_ns=s.st_mtime_ns)
assert graph_after==pres['input_graph_identity_before']
pres.update(after=after,input_graph_identity_after=graph_after,all_retained_files_unchanged=True);dump(C/'preservation.json',pres)
for unit,name in [('-B1','df-end-bytes.txt'),('-h','df-end.txt')]:
 (C/name).write_text(subprocess.check_output(['df',unit,'/share'],text=True))
dump(C/'execution-summary.json',dict(done=True,deleted_files=count,deleted_bytes=size,deleted_GiB=size/2**30,deleted_allocated_bytes=allocated,models=models,retained_files_unchanged=True,input_graph_identity_unchanged=True,raw_hdf5_remaining=0,authorization=pre['authorization'],scope=str(J),no_directories_removed=True,failed_or_skipped_files=0))
print('COMPLETE',count,size/2**30,'GiB',flush=True)
