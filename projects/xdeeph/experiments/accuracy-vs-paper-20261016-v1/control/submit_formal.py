from pathlib import Path
import json,subprocess,math,time
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/accuracy-vs-paper-20261016-v1';C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
load=lambda p:json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
assert not (C/'formal-submission.json').exists()
p=load(E/'pilot.json');assert p['status']=='done' and p['sha256_passed'];models=load(C/'models.json');resources={};submitted=[]
accounting_result=subprocess.run(['sacct','-j',p['job_id'],'--units=K','--format=JobID,State,ElapsedRaw,MaxRSS','-P','-n'],text=True,capture_output=True)
(C/'pilot-slurm-accounting.txt').write_text(accounting_result.stdout+accounting_result.stderr)
rss=[]
if accounting_result.returncode==0:
 for line in accounting_result.stdout.splitlines():
  fields=line.split('|')
  if len(fields)>3 and fields[3]:
   value=fields[3];suffix=value[-1] if value[-1].isalpha() else '';number=float(value[:-1] if suffix else value);rss.append(number*{'K':1024,'M':2**20,'G':2**30,'T':2**40,'':1}[suffix])
live=load(C/'pilot-slurm-live-memory.json');slurm_peak=max(rss+[live['observed_peak_bytes']]);measured_memory=max(slurm_peak,max(x['peak_rss_bytes'] for x in p['tasks']))
save(C/'pilot-memory.json',dict(slurm_observed_peak_bytes=slurm_peak,process_peak_bytes=max(x['peak_rss_bytes'] for x in p['tasks']),resource_basis_bytes=measured_memory,accounting_available=accounting_result.returncode==0,source='max(live sstat observation, available sacct, sampled process RSS)'))
for i,m in enumerate(models):
 if i in [0,4]:continue
 ref=next(x for x in p['tasks'] if x['model'].startswith(m['material']+'-'))
 r=dict(cpus=12,memory_MiB=math.ceil(measured_memory*1.5/2**20),time_minutes=math.ceil(ref['elapsed_seconds']*1.5/60),scratch_reserve_bytes=math.ceil(ref['peak_scratch_bytes']*1.5),pilot_model=ref['model'],pilot_job_id=ref['job_id'],measured_memory_basis_bytes=measured_memory,factor=1.5)
 resources[m['id']]=r
save(C/'formal-resources.json',resources)
for i,m in enumerate(models):
 if i in [0,4]:continue
 r=resources[m['id']];script=C/(m['id']+'.sbatch');script.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1\nexport OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"\ncd '+str(R)+'\nexec '+PY+' -B '+str(C/'workflow.py')+' formal '+str(i)+'\n')
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=12',f"--mem={r['memory_MiB']}M",f"--time={r['time_minutes']}",'--job-name=accuracy-paper-'+m['id'],f'--output={C}/formal-{m["id"]}-%j.out',f'--error={C}/formal-{m["id"]}-%j.err',str(script)]
 job=subprocess.check_output(args,text=True).strip().split(';')[0];submitted.append(dict(model=m['id'],job_id=job,command=args));save(C/'formal-submission.json',dict(jobs=submitted,concurrency_limit=None,time=time.time()))
args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--cpus-per-task=1','--mem=3G','--time=00:30:00','--job-name=accuracy-paper-aggregate','--dependency=afterany:'+':'.join(j['job_id'] for j in submitted),f'--output={C}/aggregate-%j.out',f'--error={C}/aggregate-%j.err',str(C/'aggregate.sbatch')]
job=subprocess.check_output(args,text=True).strip().split(';')[0];save(C/'aggregate-submission.json',dict(job_id=job,command=args));print('submitted',submitted,'aggregate',job,flush=True)
