from pathlib import Path
import json,hashlib,os,time,traceback,runpy
import numpy as np
O=Path(__file__).resolve().parent;ROOT=O.parent.parent;t=time.time()
paths=[]
for m,typ in [('CrI3','HwithM'),('NiBr2','HSwithM')]:
 paths.extend([Path(f'/data/home/deeph/work/xDeepH/{m}/graph/{m}-mag.train-{typ}.memory.npz'),ROOT/f'checkpoints/{m}/capacity-scan-gaussian-n96/dataset_split.json'])
def hashes():
 out={}
 for p in paths:
  h=hashlib.sha256()
  with p.open('rb') as f:
   while b:=f.read(8*1024*1024):h.update(b)
  out[str(p)]=h.hexdigest()
 return out
before=hashes();(O/'sha256-before.json').write_text(json.dumps(before,indent=2)); print('before hashes done',flush=True)
status='failed';error=None
try:
 inspection={}
 for p in paths[::2]:
  with np.load(p,allow_pickle=True) as z:
   inspection[p.parent.parent.name]={'keys':z.files[:35],'metadata':{k:z[k].tolist() for k in z.files if k.startswith('__info__:')},'structure0':{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype),'sample':z[k].tolist() if z[k].size<400 else z[k].ravel()[:10].tolist()} for k in z.files if k.startswith('0:') and not any(s in k for s in ['label','overlap'])}}
 (O/'graph-inspection.json').write_text(json.dumps(inspection,indent=2,default=str));print('inspection ready',flush=True)
 while not (O/'refetch-ready').exists():
  if time.time()-t>6500:raise TimeoutError('Comparison script not ready')
  time.sleep(5)
 runpy.run_path(str(O/'orbital_audit.py'),run_name='__main__');status='complete'
except Exception:
 error=traceback.format_exc();print(error,flush=True)
finally:
 after=hashes();(O/'sha256-after.json').write_text(json.dumps(after,indent=2))
 (O/'cpu-completion.json').write_text(json.dumps({'status':status,'error':error,'job_id':os.environ['SLURM_JOB_ID'],'node':os.uname().nodename,'restart_count':os.environ.get('SLURM_RESTART_COUNT','0'),'seconds':time.time()-t,'sha256_before':before,'sha256_after':after,'sha256_unchanged':before==after},indent=2))
