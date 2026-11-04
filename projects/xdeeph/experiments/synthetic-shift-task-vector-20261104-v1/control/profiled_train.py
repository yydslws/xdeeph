"""Native CLI under a parent profiler; PTY exposes sampled stacks without runtime patches."""
from common_local import *
import sys,pty,fcntl,termios,struct,signal
root=E/'training'/sys.argv[1]/f'lr{sys.argv[2]}';cfg=root/'config-attempt2.toml'
cmd=[str(C/'vendor/py-spy'),'top','--rate','2','--delay','15','--nonblocking','--', '/share/lws/environments/deeph-xlafix/bin/deeph','train',str(cfg)]
pid,fd=pty.fork()
if pid==0:
 os.environ['TERM']='xterm';os.execv(cmd[0],cmd)
fcntl.ioctl(fd,termios.TIOCSWINSZ,struct.pack('HHHH',45,180,0,0))
save(root/'profiled-process.json',dict(profiler_pid=pid,job_id=os.environ['SLURM_JOB_ID'],command=cmd))
def forward(sig,frame):
 try:os.kill(pid,signal.SIGINT)
 except ProcessLookupError:pass
signal.signal(signal.SIGTERM,forward)
with (root/'live-stack-attempt2.txt').open('ab',buffering=0) as log:
 while True:
  try:data=os.read(fd,65536)
  except OSError:break
  if not data:break
  log.write(data)
_,status=os.waitpid(pid,0);rc=os.waitstatus_to_exitcode(status)
save(root/'exit-attempt2.json',dict(returncode=rc,job_id=os.environ['SLURM_JOB_ID']));print('Profiled native process exited',rc,flush=True)
raise SystemExit(rc)
