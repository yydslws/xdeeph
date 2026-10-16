"""Submit measured-resource stages only after their pilots pass. No other jobs touched."""
import sys,os,json,math,subprocess
from pathlib import Path
from step1 import E,C,save
P='/share/lws/environments/deeph-xlafix/bin/python'
BASE=(C/'step2-pilot.sbatch').read_text()
def batch(name,command,cpus=8,mem=32768,minutes=240,dependency=None,array=None):
 s=BASE.replace('cri3-J-band-pilot',name).replace('--cpus-per-task=8',f'--cpus-per-task={cpus}').replace('--mem=32G',f'--mem={mem}M').replace('--time=04:00:00',f'--time={minutes//60:02}:{minutes%60:02}:00')
 # Every worker writes directly to an experiment-local file; cluster-forced stubs are archived below.
 needle='set -euo pipefail';redirect=f'\nexec >"{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-main}}.out" 2>"{C}/{name}-${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID:-main}}.err"'
 s=s.replace(needle,needle+redirect+f'\nscontrol show job "$SLURM_JOB_ID" >"{C}/slurm-${{SLURM_JOB_ID}}.txt"');s=s[:s.index('/usr/bin/time -v')]+f'/usr/bin/time -v {P} -B {command}\n';p=C/(name+'.sbatch');p.write_text(s);cmd=['sbatch','--parsable']
 if dependency:cmd+=['--dependency=afterok:'+str(dependency)]
 if array:cmd+=['--array='+array]
 cmd.append(str(p));job=subprocess.check_output(cmd,text=True).strip();return job

def logs(job,name):
 for suffix in ['out','err']:
  p=Path('/share/lws/slurm')/f'{name}-{job}.{suffix}'
  if p.exists():
   dest=C/f'cluster-{name}-{job}.{suffix}'
   if not dest.exists():p.rename(dest)
def step2():
 from fit import convergence
 models=json.loads((C/'models.json').read_text());sources=['DFT']+[m['id'] for m in models];receipts=[json.loads((E/'pilot-band'/source/'receipt.json').read_text()) for source in sources];assert all(r['passed'] for r in receipts)
 grid=convergence();groups=json.loads((C/'groups.json').read_text());tasks=[]
 for source in sources:
  for group,items in groups.items():tasks.append(dict(index=len(tasks),source=source,group=group,items=items,grid=grid))
 # Each source has its own measured memory/time/scratch; no concurrency caps.
 per_source={}
 for source,r in zip(sources,receipts):per_source[source]=dict(cpus=12,memory_MiB=math.ceil(r['peak_RSS_bytes']*1.5/2**20),time_minutes=max(1,math.ceil(r['elapsed_seconds']*1.5/60)),scratch_reserve_bytes=math.ceil(r['peak_scratch_bytes']*1.5),scale=1.5,pilot_job=r['job_id'])
 save(C/'step2-resources.json',dict(per_source=per_source,pilot_receipts=receipts));save(C/'step2-tasks.json',tasks);jobs=[]
 for i,source in enumerate(sources):
  res=per_source[source];indices=[t['index'] for t in tasks if t['source']==source];job=batch(f'cri3-J-band-{i}',f'{C}/step2.py array',res['cpus'],res['memory_MiB'],res['time_minutes'],array=f'{min(indices)}-{max(indices)}');jobs.append(job);save(C/f'step2-submission-{i}.json',dict(job_id=job,source=source,tasks=len(indices),array_concurrency_limit=None,resources=res,grid=grid))
 save(C/'step2-submission.json',dict(job_ids=jobs,tasks=len(tasks),array_concurrency_limit=None,resources=per_source,grid=grid));job=':'.join(jobs)
 fitpilot=batch('cri3-J-fit-pilot',f'{C}/fit.py pilot',dependency=job);save(C/'step3-pilot-submission.json',dict(job_id=fitpilot,dependency=job,cpus=8,memory_MiB=32768,time_minutes=240))
 advance=batch('cri3-J-final-submit',f'{C}/advance.py step3',cpus=1,mem=1024,minutes=10,dependency=fitpilot);save(C/'step3-controller.json',dict(job_id=advance,dependency=fitpilot))
 print('SUBMITTED',job,fitpilot,advance,flush=True)
def step3():
 r=json.loads((E/'pilot-fit/receipt.json').read_text());assert r['passed'];res=dict(cpus=12,memory_MiB=math.ceil(r['peak_RSS_bytes']*1.5/2**20),time_minutes=max(1,math.ceil(r['elapsed_seconds']*1.5/60)),scratch_reserve_bytes=math.ceil(r['peak_scratch_bytes']*1.5),scale=1.5,pilot_job=r['job_id']);save(C/'step3-resources.json',res);job=batch('cri3-J-fit',f'{C}/fit.py final',res['cpus'],res['memory_MiB'],res['time_minutes']);save(C/'step3-submission.json',dict(job_id=job,resources=res));print('FINAL',job,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='step2':step2()
 elif sys.argv[1]=='step3':step3()
