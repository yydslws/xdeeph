"""Experiment-only node-local disk admission; no count or concurrency limit."""
import os,json,time,math,fcntl,threading,shutil,socket,signal
from pathlib import Path
C=Path(__file__).resolve().parent
PEAK_SOURCE=C.parents[1]/'onsite-weighted-retrain-20261013-v1/control/space/pilot-original-best/scratch-peak.json'
def tree_bytes(path):
 total=0
 for root,dirs,files in os.walk(path,followlinks=False):
  for n in files:
   p=Path(root)/n
   try:
    if not p.is_symlink():total+=p.stat().st_size
   except FileNotFoundError:pass
 return total

def install(slim):
 if getattr(slim.Task,'double_long_registration',False):return
 Base=slim.Task
 class RegisteredTask(Base):
  double_long_registration=True
  def __init__(self,task_id,destination,**kwargs):
   self.registration_scratch=None;self.measured_peak=0;self.registration_stop=threading.Event()
   baseline=json.loads(PEAK_SOURCE.read_text())['measured_peak_bytes']
   for p in (C/'space-20261013').glob('*/scratch-peak.json'):
    try:baseline=max(baseline,json.loads(p.read_text())['measured_peak_bytes'])
    except FileNotFoundError:pass
   # Historical NiBr2 raw bytes are measured. Include the full 8GiB cache
   # ceiling plus model/input overhead in addition to the measured full peak.
   raw_receipt=C/'pilot/wide/receipt.json' if task_id.startswith('basis-') else C.parent/'new-results/mechanism/pilot-original-G96-long-seed42/receipt.json'
   raw=sum(x['bytes'] for x in json.loads(raw_receipt.read_text())['raw'])
   self.reserved=math.ceil(max(baseline,raw+8*2**30+256*2**20)*1.5)
   key=f"{os.environ.get('SLURM_JOB_ID','local')}-{os.environ.get('SLURM_ARRAY_TASK_ID','0')}-{os.getpid()}"
   self.registration_dest=C/'space-20261013'/key;self.registration_dest.mkdir(parents=True,exist_ok=False)
   registry=Path('/tmp/nibr2-double-long-20261013-space');registry.mkdir(exist_ok=True)
   self.registration_file=(registry/(key+'.json')).open('w+');fcntl.flock(self.registration_file,fcntl.LOCK_EX)
   json.dump(dict(reserve_bytes=0,scratch=None,waiting=True),self.registration_file);self.registration_file.flush()
   events=[]
   while True:
    with (registry/'registration.lock').open('a') as gate:
     fcntl.flock(gate,fcntl.LOCK_EX);others=0
     for p in registry.glob('*.json'):
      if p.name==key+'.json':continue
      try:
       with p.open() as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
         try:
          v=json.load(f);used=tree_bytes(v['scratch']) if v.get('scratch') else 0;others+=max(0,v['reserve_bytes']-used)
         except (ValueError,FileNotFoundError):others+=self.reserved
      except FileNotFoundError:continue
     fs=slim.fs('/tmp');share=slim.fs('/share');free=shutil.disk_usage('/tmp').free
     ready=fs['fstype'] in {'ext4','xfs','btrfs','ext3','ext2'} and fs['source']!=share['source'] and free-others>self.reserved+2*2**30
     events.append(dict(time=time.time(),free_bytes=free,outstanding_reservations_bytes=others,ready=ready))
     slim.save(self.registration_dest/'space-registration.json',dict(task_id=task_id,host=socket.gethostname(),reserve_bytes=self.reserved,margin=1.5,measured_peak_source=str(PEAK_SOURCE),measured_full_peak_bytes=baseline,measured_raw_bytes=raw,cache_ceiling_bytes=8*2**30,events=events))
     if ready:
      self.update_registration();kwargs['peak_bytes']=self.reserved
      try:super().__init__(task_id,destination,**kwargs)
      except BaseException:self.registration_file.close();raise
      self.registration_scratch=self.scratch;self.update_registration();break
    print('node-local disk unavailable; retry in 90 seconds',flush=True);time.sleep(90)
   self.registration_thread=threading.Thread(target=self.monitor_registration,daemon=True);self.registration_thread.start()
  def update_registration(self):
   f=self.registration_file;f.seek(0);f.truncate();json.dump(dict(reserve_bytes=self.reserved,scratch=str(self.registration_scratch) if self.registration_scratch else None),f);f.flush()
  def monitor_registration(self):
   while not self.registration_stop.wait(5):self.measured_peak=max(self.measured_peak,tree_bytes(self.registration_scratch))
  def finish(self):
   self.measured_peak=max(self.measured_peak,tree_bytes(self.scratch));return super().finish()
  def __exit__(self,typ,err,tb):
   try:
    for sig,handler in self.handlers.items():signal.signal(sig,handler)
    if typ or self.receipt.get('status')!='done':
     self.receipt.update(status='failed',reason=repr(err),node_local_scratch_preserved=str(self.scratch));slim.save(self.dest/'receipt.json',self.receipt)
   finally:
    self.registration_stop.set();self.registration_thread.join()
    slim.save(self.registration_dest/'scratch-peak.json',dict(measured_peak_bytes=self.measured_peak,reserve_bytes=self.reserved,sample_seconds=5))
    self.registration_file.close()
   return False
 slim.Task=RegisteredTask
