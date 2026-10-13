import ast, os, json, time, threading, fcntl, socket, shutil, tempfile, multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
C=Path(__file__).resolve().parents[1]
def save(p,v):
 p.write_text(json.dumps(v))
def worker(root,dest,queue,release):
 source=(C/'evaluate.py').read_text();tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reservation')
 text=ast.unparse(node).replace("Path('/tmp/onsite-weighted-20261013-space')",'Path('+repr(root)+')').replace('time.sleep(90)','time.sleep(0.05)')
 scope=dict(globals());scope['slim']=SimpleNamespace(fs=lambda p:dict(source='local' if p=='/tmp' else 'share',fstype='ext4'));scope['shutil']=SimpleNamespace(disk_usage=lambda p:SimpleNamespace(free=27*2**30));scope['tree_bytes']=lambda p:0
 exec(text,scope);r=scope['Reservation'](10*2**30,Path(dest));queue.put(('admitted',os.getpid()));assert release.wait(10);r.close();queue.put(('ended',os.getpid()))
if __name__=='__main__':
 with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
  root=Path(tmp)/'registry';root.mkdir();q=mp.Queue();a=mp.Event();b=mp.Event();procs=[]
  for i in range(4):
   d=Path(tmp)/str(i);d.mkdir();p=mp.Process(target=worker,args=(str(root),str(d),q,a if i<2 else b));procs.append(p)
  # Start first pair, verify admission, then start second pair.
  for p in procs[:2]:p.start()
  first=[q.get(timeout=10),q.get(timeout=10)];assert all(x[0]=='admitted' for x in first);print('PASS first 2 admitted',first,flush=True)
  for p in procs[2:]:p.start()
  time.sleep(.4);assert q.empty();assert len(list(root.glob('*.json')))==2;print('PASS other 2 waiting, no registration files',flush=True)
  a.set();events=[q.get(timeout=10) for _ in range(4)];assert sum(x[0]=='admitted' for x in events)==2;print('PASS first 2 ended, other 2 admitted',events,flush=True);b.set()
  for p in procs:p.join(10);assert p.exitcode==0
  print('PASS all 4 finished; fake free=27 GiB, reserve=10 GiB, headroom=2 GiB',flush=True)
