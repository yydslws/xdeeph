"""Node-local disk admission; scientific CPU entry remains workflow.run."""
import os,sys,json,time,fcntl,math,socket,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent;C=E/'control'
sys.path.insert(0,str(E));import importlib.util
spec=importlib.util.spec_from_file_location('resume',E/'cpu-resume.py');resume=importlib.util.module_from_spec(spec);spec.loader.exec_module(resume)
def used(path):
 total=0
 if path.exists():
  for directory,dirs,files in os.walk(path,followlinks=False):
   for name in files:
    try:
     p=Path(directory)/name
     if not p.is_symlink():total+=p.stat().st_blocks*512
    except FileNotFoundError:pass
 return total

def run(group,index):
 entry=resume.load(C/('cpu-pending-'+group+'.json'))[index];dest=Path(entry['path'])
 if (dest/'receipt.json').exists():resume.validate(dest,entry);return
 cfg=resume.load(C/'speedup-resources.json');budget=cfg['local_reservation_bytes']
 registry=Path('/tmp')/('cri3-wide-degrees-20261012-v1-space-'+str(os.getuid()));registry.mkdir(mode=0o700,exist_ok=True)
 claim=registry/(str(os.getpid())+'.json');lock=registry/'lock';wait_start=time.monotonic()
 telemetry=C/'speedup-telemetry'/str(os.environ['SLURM_JOB_ID']);telemetry.mkdir(parents=True,exist_ok=True)
 while True:
  with lock.open('a') as handle:
   fcntl.flock(handle,fcntl.LOCK_EX);remaining=0
   for p in registry.glob('*.json'):
    r=resume.load(p)
    try:os.kill(r['pid'],0)
    except ProcessLookupError:p.unlink();continue
    actual=0;receipt=Path(r['destination'])/'receipt.json'
    if receipt.exists():
     try:
      rr=resume.load(receipt);actual=used(Path(rr['scratch']))
     except (FileNotFoundError,json.JSONDecodeError):
      # A concurrent receipt update may temporarily remove the file.
      # Keep the entire reservation until a complete receipt is readable.
      actual=0
    remaining+=max(0,r['bytes']-actual)
   import shutil
   free=shutil.disk_usage('/tmp').free
   startup=resume.load(E/'space-estimate.json')['local_peak_bytes']+2*2**30
   if free>max(startup,remaining+budget+2*2**30):
    resume.save(claim,dict(pid=os.getpid(),bytes=budget,destination=str(dest),job=os.environ['SLURM_JOB_ID']));break
  time.sleep(10)
 resume.save(telemetry/'admission.json',dict(node=socket.gethostname(),local_reservation_bytes=budget,wait_seconds=time.monotonic()-wait_start,free_bytes_at_admission=free,other_remaining_reservations_bytes=remaining))
 try:
  import workflow as f
  finish=f.StatsTask.finish
  def measured_finish(task):
   # Outputs coexist until original finish verifies statistics and removes owned scratch.
   resume.save(telemetry/'scratch-before-cleanup.json',dict(bytes=used(task.scratch),scratch=str(task.scratch),phase='after statistics, before owned-scratch cleanup'))
   return finish(task)
  f.StatsTask.finish=measured_finish
  resume.task(group,index)
 finally:
  with lock.open('a') as handle:
   fcntl.flock(handle,fcntl.LOCK_EX)
   if claim.exists():claim.unlink()
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
