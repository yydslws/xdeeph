import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,csv,zipfile,io,hashlib
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';OLD=R/'experiments/lkag-exchange-20261017-v1';A=R/'experiments/moment-range-audit-20261018-v1'
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
MS=json.loads((OLD/'control/models.json').read_text());G={'NiBr2':R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz','CrI3':Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')}
if __name__=='__main__':
 paths=[Path('/share/lws/AGENTS.md'),R/'AGENTS.md',R/'HANDOFF.md',*G.values(),*A.glob('*.csv'),OLD/'control/models.json',OLD/'control/selection.json',C/'predeclared.md']
 for m in MS:
  paths.append(Path(m['split']));paths.extend(f for f in Path(m['source_model']).rglob('*') if f.is_file())
 for d in [OLD/'control',R/'experiments/onsite-shift-correction-20261017-v1/control',R/'experiments/frozen-vs-full-response-20261018-v1/control',R/'control/storage-slim-20261011/v2']:
  paths.extend(d.glob('*.py'))
 paths.extend(OLD.glob('noncollinear/**/result.json'))
 for mat in G:paths.append(R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if mat=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml'))
 save(C/'sha256-start.json',{str(p):sha(p) for p in sorted(set(paths))});save(C/'models.json',MS)
 excluded={mat:{r['structure_id'] for r in csv.DictReader((A/'outside-configurations.csv').open()) if r['material']==mat and int(r['outside_magnetic_atoms'])>0} for mat in G}
 selection={};stats={}
 for mat,g in G.items():
  models=[m for m in MS if m['material']==mat];splits=[json.loads(Path(m['split']).read_text()) for m in models];ids=set.intersection(*[set(map(str,s['validate']+s['test'])) for s in splits]);train=set(map(str,splits[0]['train']));rows=[];mags=[]
  with zipfile.ZipFile(g) as z:
   allids=list(map(str,rd(z,'__info__:all_structure_id')))
   for i,sid in enumerate(allids):
    if sid not in ids and sid not in train:continue
    x=rd(z,f'{i}:x');m=np.asarray(rd(z,f'{i}:magmom'),np.float64)[x==(28 if mat=='NiBr2' else 24)]
    if sid in train:mags.extend(m[:,1].tolist())
    if sid not in ids:continue
    th,ph=np.deg2rad(m[:,2]),np.deg2rad(m[:,3]);u=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)];mean=u.mean(0);alignment=float(np.linalg.norm(mean));angles=np.rad2deg(np.arccos(np.clip(u@(mean/alignment),-1,1)));rows.append(dict(id=sid,index=i,alignment=alignment,mean_angle_deg=float(angles.mean()),max_angle_deg=float(angles.max()),excluded=sid in excluded[mat]))
  rows.sort(key=lambda r:(-r['alignment'],r['id']));selected=[r for r in rows if not r['excluded']][:4];selection[mat]=dict(selected=selected,ranking=rows,excluded=sorted(excluded[mat]),candidate_count=len(ids));stats[mat]=dict(min=float(min(mags)),max=float(max(mags)),mean=float(np.mean(mags)),atoms=len(mags),magmom_column=1)
  print(mat,selected,stats[mat],flush=True)
 save(C/'selection.json',selection);save(C/'training-moments.json',stats)
 # Protect all newly selected overlap files before their first matrix read.
 before=json.loads((C/'sha256-start.json').read_text())
 for s in selection['CrI3']['selected']:
  p=R/'experiments/cri3-exchange-j-20261016-v1/overlap'/(s['id'].split('_')[0]+'.npz');before[str(p)]=sha(p)
 save(C/'sha256-start.json',before)
