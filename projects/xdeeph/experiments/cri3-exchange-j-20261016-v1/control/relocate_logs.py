import os,json
from pathlib import Path
C=Path(__file__).resolve().parent
job=os.environ['SLURM_JOB_ID'];array=os.environ.get('SLURM_ARRAY_JOB_ID');task=os.environ.get('SLURM_ARRAY_TASK_ID');name=os.environ['SLURM_JOB_NAME'];records=[]
for suffix in ['out','err']:
 candidates=[Path('/share/lws/slurm')/f'{name}-{job}.{suffix}']
 if array:candidates.insert(0,Path('/share/lws/slurm')/f'{name}-{array}_{task}.{suffix}')
 for p in candidates:
  if p.is_file():
   dest=C/p.name
   if not dest.exists():p.rename(dest);records.append(dict(cluster_overridden_path=str(p),retained_path=str(dest)))
(C/f'log-relocation-{job}.json').write_text(json.dumps(records,indent=2))
