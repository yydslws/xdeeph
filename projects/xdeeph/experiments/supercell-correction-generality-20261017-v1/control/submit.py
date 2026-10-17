import subprocess,json,sys,csv
from pathlib import Path
C=Path(__file__).resolve().parent;R=C.parents[2];PY='/share/lws/environments/deeph-xlafix/bin/python'
def submit(phase,array,extra=None):
 p=C/(phase+'.sbatch');p.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\nexport OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\ncd '+str(R)+'\n'+PY+' -B '+str(C/'workflow.py')+' '+phase+' "$SLURM_ARRAY_TASK_ID"\n')
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=8','--mem=64000M','--time=24:00:00','--array='+array,'--job-name=general-'+phase,'--output='+str(C)+'/'+phase+'-%A_%a.out','--error='+str(C)+'/'+phase+'-%A_%a.err']+(extra or [])+[str(p)]
 job=subprocess.check_output(args,text=True).strip().split(';')[0];(C/(phase+'-submission.json')).write_text(json.dumps(dict(job_id=job,command=args),indent=2));print(job)
if __name__=='__main__':
 phase=sys.argv[1]
 if phase=='pilot':submit(phase,'0,5')
 elif phase=='full':
  ms=json.loads((C/'models.json').read_text())
  for i in [0,5]:assert json.loads((C.parent/'pilot'/ms[i]['id']/'completion.json').read_text())['passed']
  for i in [0,5]:
   rows=list(csv.DictReader((C.parent/'pilot'/ms[i]['id']/'rows.csv').open()));assert len(rows)==10 and all(float(r['H_relative_Frobenius'])<=1e-12 for r in rows)
  submit(phase,'0-8')
