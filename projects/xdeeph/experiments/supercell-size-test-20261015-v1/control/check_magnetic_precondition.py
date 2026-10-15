import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1')
import zipfile,io,json
from pathlib import Path
import numpy as np
E=Path('/share/lws/projects/xdeeph/experiments/supercell-size-test-20261015-v1')
with zipfile.ZipFile('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz') as z:
 def rd(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
 ids=rd('__info__:all_structure_id');ref=rd('0:magmom');changes=[];mins=[];maxs=[]
 for i,sid in enumerate(ids):
  m=rd(f'{i}:magmom');ni=rd(f'{i}:x')==28
  assert m.shape==ref.shape
  d=float(abs(m[:,:2]-ref[:,:2]).max())
  if d:changes.append({'index':i,'structure_id':str(sid),'maximum_difference_first_two_columns':d,'first_Ni_magnitude':float(m[ni,1][0])})
  mins.append(float(m[ni,1].min()));maxs.append(float(m[ni,1].max()))
 result={'job_id':os.environ['SLURM_JOB_ID'],'columns':'magmom columns: magnetic flag, magnitude, polar angle, azimuthal angle; inspect existing input-generation code for convention','structure0_id':str(ids[0]),'structure0_Ni_magnitudes':ref[rd('0:x')==28,1].tolist(),'structures_with_magnitude_or_flag_different_from_structure0':len(changes),'changes_first10':changes[:10],'Ni_magnitude_min':min(mins),'Ni_magnitude_max':max(maxs),'only_magnetic_directions_differ':not changes}
 (E/'control/magnetic-precondition.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result),flush=True)
