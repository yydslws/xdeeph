from pathlib import Path
import fcntl,json,socket,time
root=Path('/tmp/nibr2-double-long-20261013-space');changed=[]
with (root/'registration.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for p in root.glob('*.json'):
  with p.open('r+') as f:
   text=f.read()
   if not text.strip():
    f.seek(0);json.dump(dict(reserve_bytes=0,scratch=None,waiting=True),f);f.flush();changed.append(p.name)
record=dict(host=socket.gethostname(),time=time.time(),initialized_waiting_registrations=changed)
C=Path(__file__).resolve().parent
(C/('repair-registration-'+socket.gethostname()+'.json')).write_text(json.dumps(record,indent=2))
print(record['host'],len(changed),flush=True)
