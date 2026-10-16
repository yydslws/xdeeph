import json,os,sys,time,subprocess,traceback
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];PY='/share/lws/environments/deeph-xlafix/bin/python';models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def submit(stage):
 subprocess.run([PY,'-B',str(C/'submit.py'),stage],check=True)
def wait_files(paths,predicate=None):
 while True:
  for p in paths:
   failed=p.parent/'checks.json'
   if not p.exists() and failed.exists() and load(failed).get('passed') is False and load(failed).get('error'):raise RuntimeError(str(failed)+': '+str(load(failed)['error']))
  values=[load(p) for p in paths if p.exists()]
  if len(values)==len(paths):
   if predicate and not all(predicate(x) for x in values):raise RuntimeError('前置检查未通过：'+repr(values))
   return values
  time.sleep(20)
def aggregate(extra):
 script=C/'aggregate.sbatch';script.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8\ncd '+str(R)+'\n/usr/bin/time -v '+PY+' -B '+str(C/'aggregate.py')+'\n')
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=8','--mem=32G','--time=04:00:00','--job-name=cri3-bands-aggregate']+extra+[str(script)];jid=subprocess.check_output(args,text=True).strip().split(';')[0];save(C/'aggregate-submission.json',dict(job_id=jid));return jid
try:
 assert load(E/'gates'/models[0]['id']/'receipt.json')['passed']
 submit('gates');save(E/'completion.json',dict(status='gates_submitted',continuation_job_id=os.environ['SLURM_JOB_ID'],gates=load(C/'gate-submission.json')))
 wait_files([E/'gates'/m['id']/'receipt.json' for m in models],lambda r:r['passed'])
 submit('tube-pilot');wait_files([E/'inference'/models[0]['id']/'radial/receipt.json']);submit('tube-formal');submit('kpoints')
 while True:
  submit('kpoints');submitted=load(C/'k-submission.json');save(E/'completion.json',dict(status='kpoints_submitted',continuation_job_id=os.environ['SLURM_JOB_ID'],tasks=submitted))
  if len(submitted)==8:break
  # A controller which has failed writes checks.json, never a ready receipt.
  failures=[]
  for m in models:
   for mag in ['radial','fm']:
    p=E/'inference'/m['id']/mag/'checks.json'
    if p.exists() and not load(p).get('passed',False):failures.append(str(p))
  if failures:raise RuntimeError('纳米管推理失败：'+repr(failures))
  time.sleep(30)
 job=aggregate(['--dependency=afterany:'+':'.join(r['cleanup_job_id'] for r in submitted)]);save(C/'continuation-receipt.json',dict(status='all_stages_submitted',job_id=os.environ['SLURM_JOB_ID'],aggregation_job_id=job))
except Exception as ex:
 traceback.print_exc();save(C/'continuation-receipt.json',dict(status='stopped',error=repr(ex),job_id=os.environ['SLURM_JOB_ID']));aggregate([]);raise
