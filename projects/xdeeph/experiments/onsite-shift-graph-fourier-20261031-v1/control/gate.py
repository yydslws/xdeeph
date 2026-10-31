import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/onsite-shift-graph-fourier-20261031-v1';N=R/'experiments/ni3d-onsite-shift-20261012-v1'
sys.path.insert(0,str(R/'control/robust-implied-exchange-20261010-v1'))
from regression import regress
assert os.environ.get('SLURM_JOB_ID')
z=np.load(N/'retry2/models/NiBr2-G96-long/statistics.npz');ref=np.load(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/reference.npz');x=ref['X'];ids=list(map(str,ref['structures']));assert list(map(str,z['structures']))==ids
# a already subtracts one model-wide cS, matching historical baseline.
de=[]
for i,sid in enumerate(ids):
 with np.load(N/'retry2/models/NiBr2-G96-long/onsite'/f'{sid}.npz') as b:
  ov=b['Ni_Sdd'];n=ov.shape[1];spin=np.zeros_like(b['Ni_sensitivity']);spin[:,:n,:n]=ov;spin[:,n:,n:]=ov
  occ=(b['Ni_sensitivity']*spin).real.sum((1,2));de.append(occ@z['a'][i])
de=np.array(de);assert np.max(abs(de-z['a_b_c'][:,0]))<1e-10
j=lambda y: -regress(x,np.asarray(y).reshape(len(x),-1),huber=True)[0][0,0]/27
D=np.load(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/DFT-training-occupied-eigenvalues.npy')[:,:,108:288].sum(2).mean(1)
y=np.column_stack([D,z['energies'][:,1],z['energies'][:,1]-de,z['energies'][:,2]])
v=j(y);rat=v/v[0]
receipt=dict(job=os.environ['SLURM_JOB_ID'],baseline=float(rat[1]),all_shells_first_order=float(rat[2]),historical_exact=float(rat[3]),first_order_vs_exact=float(rat[2]-rat[3]),max_first_order_energy_closure=float(np.max(abs(de-z['a_b_c'][:,0]))),passed=bool(abs(rat[1]-.724)<.01 and abs(rat[3]-.968)<.01 and abs(rat[2]-rat[3])<.02),comparison='first-order vs historical exact; absolute ratio difference <0.02; historical anchors within 0.01')
(E/'control/gate.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
