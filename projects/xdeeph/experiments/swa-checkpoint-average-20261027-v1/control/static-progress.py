"""Non-selective interim static measurements; never issue an SWA verdict early."""
import sys
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
from shared import *
from regression import regress
E=Path(__file__).resolve().parents[1]
assert os.environ.get('SLURM_JOB_ID');ms=load(E/'control/models.json');rows=[]
M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
with np.load(M/'reference.npz') as a:ids=list(map(str,a['structures']));X=a['X'].copy()
ev=np.load(M/'DFT-training-occupied-eigenvalues.npy',mmap_mode='r');dft=ev[:,:,108:288].sum(2).mean(1)
for m in ms:
 alias=m.get('evaluate_as',m['id']);split=load(m['split']);allids=split['train']+split['validate'];data={}
 for j,sid in enumerate(allids):
  file=E/'metrics'/alias/'inference'/f'{j//50:03d}'/'structures'/f'{sid}.json'
  if file.exists():data[sid]=load(file)
 if len(data)!=len(allids):continue
 yy=np.column_stack([dft,[data[s]['energy_eV'] for s in ids]]);j=-regress(X,yy,huber=True)[0][0,0,:]/27
 mae=bootstrap_mean([data[s]['supervised_MAE'] for s in split['validate']]);rows.append(dict(model=m['id'],MAE_eV=mae[0],MAE_CI95=mae[1:],band_J13_DFT=float(j[1]/j[0]),verdict='pending response and paired bootstrap; interim values only'))
save(E/'static-progress.json',rows)
print(rows,flush=True)
