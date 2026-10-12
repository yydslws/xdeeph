import os,sys,json,csv,hashlib,zipfile,io,importlib.util
from pathlib import Path
R=Path('/share/lws/projects/xdeeph')
E=R/'experiments/onsite-weighted-retrain-20261013-v1'
M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
V=R/'experiments/j-error-decomposition-20261012-v2'
SOURCE=R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
CONFIG=R/'runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long/config.toml'
MODEL=R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model'
SPLIT=MODEL.parent/'dataset_split.json'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(E/'control/mpl'))
sys.path[:0]=[str(R/'code'),str(R/'control/storage-slim-20261011/v2'),str(R/'control/robust-implied-exchange-20261010-v1')]
import numpy as np
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.new');q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)
def csvout(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def nb(v):
 b=io.BytesIO();np.save(b,v,allow_pickle=False);return b.getvalue()
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def target_slots(keys,atoms,common=19):
 selected=np.zeros((len(keys),2,2,common,common),bool)
 for e,k in enumerate(keys):
  if np.all(k[:3]==0) and k[3]==k[4]:
   ix=np.arange(9,14) if atoms[k[3]]==28 else np.arange(3,9)
   selected[e][:,:,ix[:,None],ix]=True
 return selected.reshape(len(keys),-1)
def hashes(phase):
 p=E/'preservation-check.json'
 if phase=='start':
  paths=[R/'HANDOFF.md',SOURCE,CONFIG,SPLIT]+[p for p in MODEL.rglob('*') if p.is_file()]
  save(p,dict(phase=phase,files={str(q):dict(start_sha256=sha(q),bytes=q.stat().st_size) for q in paths}))
 else:
  v=load(p)
  for q,d in v['files'].items():d['end_sha256']=sha(q);d['unchanged']=d['start_sha256']==d['end_sha256']
  v.update(phase=phase,all_unchanged=all(d['unchanged'] for d in v['files'].values()));save(p,v);assert v['all_unchanged']
