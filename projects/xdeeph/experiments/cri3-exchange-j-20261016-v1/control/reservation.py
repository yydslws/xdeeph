def tree_bytes(p):
 total=0
 for directory,ds,fs in os.walk(p,followlinks=False):
  for n in fs:
   q=Path(directory,n)
   try:
    if not q.is_symlink():total+=q.stat().st_size
   except FileNotFoundError:pass
 return total

class Reservation:
 def __init__(self,reserve,dest):
  self.reserve=int(reserve);self.dest=dest;self.scratch=None;self.peak=0;self.stop=threading.Event()
  root=Path('/tmp/onsite-weighted-20261013-space');root.mkdir(exist_ok=True);gate=root/'registration.lock';key=f'{os.environ.get("SLURM_JOB_ID","local")}-{os.environ.get("SLURM_ARRAY_TASK_ID","0")}-{os.getpid()}'
  events=[]
  while True:
   with gate.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);others=0
    for p in root.glob('*.json'):
     if p.name==key+'.json':continue
     with p.open() as f:
      try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError:
       try:
        v=json.load(f);used=tree_bytes(v['scratch']) if v.get('scratch') else 0;others+=max(0,v['reserve_bytes']-used)
       except (ValueError,FileNotFoundError):
        events.append(dict(time=time.time(),event='unreadable_locked_file',path=str(p),counted_bytes=0))
    fs=slim.fs('/tmp');share=slim.fs('/share');free=shutil.disk_usage('/tmp').free;ok=fs['source']!=share['source'] and fs['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and free-others>self.reserve+2*2**30
    events.append(dict(time=time.time(),free_bytes=free,outstanding_reserved_bytes=others,reserve_bytes=self.reserve,ready=ok));save(dest/'space-registration.json',dict(hostname=socket.gethostname(),events=events))
    if ok:
     self.f=(root/(key+'.json')).open('w+');fcntl.flock(self.f,fcntl.LOCK_EX)
     self.update();break
   print('waiting for node-local disk, seconds=90',flush=True);time.sleep(90)
 def update(self):
  self.f.seek(0);self.f.truncate();json.dump(dict(reserve_bytes=self.reserve,scratch=str(self.scratch) if self.scratch else None),self.f);self.f.flush()
 def monitor(self):
  while not self.stop.wait(5):
   if self.scratch:self.peak=max(self.peak,tree_bytes(self.scratch))
 def start(self,p):self.scratch=p;self.update();self.thread=threading.Thread(target=self.monitor,daemon=True);self.thread.start()
 def close(self):
  self.stop.set()
  if hasattr(self,'thread'):self.thread.join()
  save(self.dest/'scratch-peak.json',dict(measured_peak_bytes=self.peak,reserve_bytes=self.reserve,sample_interval_seconds=5,margin=1.5));self.f.close()
