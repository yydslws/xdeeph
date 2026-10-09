import sys,json
from pathlib import Path
import numpy as np,h5py
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');sys.path.insert(0,str(C));import analyze_energy as x
p=x.plan();results=[]
for m in p['models']:
 job=Path(m['jobs']['circle']['directory']);rt=x.a.read(job/'runtime.json')
 if 'finished' not in rt or not any('cuda' in d.lower() for d in rt['devices']):continue
 cp=x.a.output_index(job,[r['state_id'] for r in p['records']])[p['records'][0]['state_id']]
 vp=x.a.output_index(Path(m['jobs']['validation']['directory']),p['structures'])['256']
 with h5py.File(cp) as a,h5py.File(vp) as b:
  assert np.array_equal(a['atom_pairs'][:],b['atom_pairs'][:]);diff=a['entries'][:]-b['entries'][:]
 result={'label':m['label'],'gpu_curve_zero':str(cp),'cpu_validation_256':str(vp),'H_max_abs_difference':float(abs(diff).max()),'H_RMS_difference':float(np.sqrt(np.mean(abs(diff)**2)))}
 if (job.parent/'eigenvalues.npz').exists():
  with np.load(job.parent/'eigenvalues.npz') as a,np.load(Path(m['jobs']['validation']['directory']).parent/'eigenvalues.npz') as b:
   ee=a['eigenvalues'][0];vv=b['prediction'][p['structures'].index('256')];result['eigenvalue_max_abs_difference']=float(abs(ee-vv).max());result['occupied_E_grid4x4_difference']=float(ee[:,:288].sum(axis=1).mean()-vv[:,:288].sum(axis=1).mean())
 assert result['H_max_abs_difference']<1e-9;results.append(result)
(C/'cpu-gpu-zero-comparison.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
