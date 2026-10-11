"""Recompute all pilot wide scores from NPZ after scratch has been deleted."""
import os,sys,json,csv,itertools
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path[:0]=[str(B),str(R/'code')]
import numpy as np
from evaluation.smoothness.metrics import taylor_residual,frobenius,signal_to_noise
from storage_slim import write,save
rows=[]
for mat in ['CrI3','NiBr2']:
 d=B/'pilot'/mat;r=json.loads((d/'receipt.json').read_text());assert r['status']=='done' and r['scratch_deleted'];a=np.load(next((d/'compact').glob('*.npz')),allow_pickle=False);records=json.loads(str(a['records_json']));ix={r['state_id']:i for i,r in enumerate(records)};data=a['data'];zeros=[data[ix[r['state_id']]] for r in records if r['kind']=='zero'];center=zeros[0];noise=max(frobenius(v-center) for v in zeros[1:])
 old=list(csv.DictReader((d/'direction-residuals.csv').open()))
 for rr in old:
  atom=int(rr['atom']);az=float(rr['azimuth_deg']);selected=[r for r in records if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az];x=taylor_residual(center,np.stack([data[ix[r['state_id']]] for r in selected]),np.array([r['sign']*r['absolute_step'] for r in selected]));vals=dict(zip(['residual','residual_norm','response_norm'],x));vals['zero_noise_norm']=noise;vals['SNR']=signal_to_noise(vals['response_norm'],noise,6)
  for k,v in vals.items():
   assert v==float(rr[k]),(mat,atom,az,k,v,rr[k]);rows.append(dict(material=mat,atom=atom,azimuth_deg=az,field=k,HDF5_statistics=rr[k],compact_statistics=v,difference=abs(v-float(rr[k])),bitwise=True))
 a.close()
write(B/'pilot-compact-recomputed.csv',rows);save(B/'pilot-compact-recomputed.json',dict(done=True,rows=len(rows),all_bitwise=True,raw_hdf5_required=False));print('PILOT_COMPACT_RECOMPUTED',len(rows))
