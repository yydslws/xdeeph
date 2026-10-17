import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,hashlib,zipfile,io
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';V=R/'experiments/onsite-shift-correction-20261017-v1'
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
GRAPHS={'NiBr2':R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz','CrI3':Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')}
if __name__=='__main__':
 ms=json.loads((V/'control/models.json').read_text());save(C/'models.json',ms)
 paths=[R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md'),V/'control/models.json',*GRAPHS.values()]
 for m in ms:
  paths+=[Path(m['split'])];paths += [p for p in Path(m['source_model']).rglob('*') if p.is_file()]
 paths += list((V/'control').glob('*.py'))
 paths += [R/'experiments'/e/f for e in ['onsite-shift-correction-20261017-v1','onsite-shift-diagnosis-20261017-v2'] for f in ['report.md','completion.json']]
 before={str(p):sha(p) for p in sorted(set(paths))};save(C/'sha256-before.json',before)
 selection={}
 for mat,graph in GRAPHS.items():
  models=[m for m in ms if m['material']==mat];ids=set.intersection(*[set(json.loads(Path(m['split']).read_text())['validate']) for m in models]);scores=[]
  with zipfile.ZipFile(graph) as z:
   allids=list(map(str,rd(z,'__info__:all_structure_id')))
   for i,sid in enumerate(allids):
    if sid not in ids:continue
    x=rd(z,f'{i}:x');mag=rd(z,f'{i}:magmom');mag=np.asarray(mag[x== (28 if mat=='NiBr2' else 24)],np.float64);th,ph=np.deg2rad(mag[:,2]),np.deg2rad(mag[:,3]);u=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)];mean=u.mean(0);score=float(np.linalg.norm(mean));axis=mean/score;angle=float(np.rad2deg(np.arccos(np.clip(u@axis,-1,1))).max());scores.append(dict(id=sid,index=i,alignment=score,max_angle_deg=angle,axis=axis.tolist()))
  scores.sort(key=lambda s:(-s['alignment'],s['id']));chosen=[];geos=set()
  for s in scores:
   geo=s['id'].split('_')[0]
   if mat=='CrI3' and geo in geos:continue
   chosen.append(s);geos.add(geo)
   if len(chosen)==4:break
  selection[mat]=dict(validation_intersection=len(ids),selected=chosen,passed=len(chosen)==4 and all(s['max_angle_deg']<=15 for s in chosen),best=scores[0])
 save(C/'selection.json',selection);print(json.dumps(selection,indent=2))
 # Include S for selected CrI3 geometries before matrix reads.
 for s in selection['CrI3']['selected']:
  p=R/'experiments/cri3-exchange-j-20261016-v1/overlap'/(s['id'].split('_')[0]+'.npz');before[str(p)]=sha(p)
 save(C/'sha256-before.json',before)
