import os,sys,fcntl,json,shutil,socket
from pathlib import Path
import ensemble as e
# Cache size changes only disk policy; inference precision and scientific configuration stay identical.
e.st.CACHE_LIMIT=512*2**20
class ParallelTask(e.Task):
 def __init__(self,*args,**kwargs):
  kwargs['peak_bytes']=max(kwargs.get('peak_bytes',0),18*2**30)
  super().__init__(*args,**kwargs)
e.Task=ParallelTask
record=e.js(e.C/'parallel-layout.json');node=socket.gethostname();capacity=record['nodes'][node]['slots'];locks=[];selected=None
# Independent task slot locks are held for the entire inference/reduction lifecycle.
for slot in range(capacity):
 f=open('/tmp/xdeeph-seed-ensemble-20261011-v1-parallel-'+str(slot)+'.lock','a')
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);selected=slot;locks.append(f);break
 except BlockingIOError:f.close()
if selected is None:raise RuntimeError('No local ensemble slot; refusing inference startup')
free=shutil.disk_usage('/tmp').free
if free<26*2**30:raise RuntimeError('Less than22GiB local task reservation +4GiB headroom; refusing inference, no share fallback')
t=e.js(e.C/sys.argv[1])[int(sys.argv[2])]
a=dict(node=node,slot=selected,capacity=capacity,free_bytes_before=free,task=t,local_cache_limit_per_seed_bytes=e.st.CACHE_LIMIT,job=os.environ.get('SLURM_JOB_ID'),array_index=os.environ.get('SLURM_ARRAY_TASK_ID'))
p=e.C/('parallel-admission-'+str(a['job'])+'-'+str(a['array_index'])+'.json');e.save(p,a)
if t['mode']=='mechanism':e.mechanism(t['combo'])
else:e.wide_one(t['combo'],t['sid'])
a.update(done=True,free_bytes_after=shutil.disk_usage('/tmp').free);e.save(p,a)
