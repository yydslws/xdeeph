"""Submit only after measured pilots pass; no polling daemon or GPU resource request."""
import os,sys,json,math,subprocess,time
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph/bin/python'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def submit(name,args,seconds,memory_mib,cpus=8,dependency=None,array=None):
 path=C/(name+'.sbatch');cmd=[PY,'-B',str(C/'pipeline.py'),*map(str,args)] if args[0]!='finalize' else [PY,'-B',str(C/'closeout.py')]
 import shlex
 path.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexec '+shlex.join(cmd)+'\n')
 command=['sbatch','--parsable','--job-name='+name,'--cpus-per-task='+str(cpus),'--mem='+str(memory_mib)+'M','--time='+str(math.ceil(seconds/60)),'--exclude=qdd10nb24a01g1']
 if dependency:command+=['--dependency='+('afterany:' if args[0]=='finalize' else 'afterok:')+':'.join(map(str,dependency))]
 if array:command+=['--array='+array]
 command+=[str(path)];job=subprocess.check_output(command,text=True).strip().split(';')[0];assert job.isdigit()
 record=dict(job_id=job,name=name,args=args,memory_mib=memory_mib,cpus=cpus,time_seconds=seconds,dependencies=dependency,array=array,submitted_unix=time.time(),GPU_requested=False)
 save(C/f'submission-{job}.json',record);return job

def advance():
 gate=load(E/'pilot/comparison.json');assert gate['passed']
 ip=load(C/'pilot-resources.json');lp=load(E/'models/NiBr2-G96-long/learning-pilot/resources.json');assert lp['passed']
 assert load(C/'pilot-sha256-after.json')['all_unchanged']
 ms=load(C/'models.json')
 # Numerical stage uses same 20-structure chunk size. Seven eigensolves account for
 # DFT/base/four deployable variants/oracle. Additional Cr 6x6 vs Ni4x4 grid.
 memory=max(2048,math.ceil(ip['peak_RSS_bytes']*1.5/2**20));scratch=math.ceil(ip['peak_scratch_bytes']*1.5)
 timing=max(600,math.ceil(ip['elapsed_seconds']*1.5*7*36/16))
 save(C/'full-resources.json',dict(memory_mib=memory,scratch_reserve_bytes=scratch,time_seconds=timing,scale=1.5,source_pilot=ip,learning_pilot=lp,energy_modes=7,max_grid_scaling=36/16,share_limit_bytes=20*2**30))
 alljobs=[]
 for index,m in enumerate(ms):
  split=load(m['split']);tasks=[]
  if m['material']=='CrI3':
   for chunk in range(math.ceil(len(split['train'])/20)):
    tasks.append(submit(f'osc-tr-{index}-{chunk}',['train',index,chunk],timing,memory))
  # n^3 time and n^2 extra kernel memory conservative extrapolation. Resource
  # accounting includes analytical dense kernel bound; no silent downsampling.
  ratio=len(split['train'])/20;maxatoms=24 if m['material']=='CrI3' else 18;n=maxatoms*len(split['train']);pilotn=18*20
  learningmem=max(2048,math.ceil(1.5*(lp['peak_RSS_bytes']+6*8*max(0,n*n-pilotn*pilotn))/2**20))
  cpus=max(8,math.ceil(learningmem/(15000)))
  timingfile=E/'models/NiBr2-G96-long/learning-pilot/timing.json'
  measured=load(timingfile) if timingfile.exists() else None
  seconds=max(3600,math.ceil(1.5*((measured['krr_seconds']*ratio**3+measured['non_krr_seconds']*ratio) if measured else lp['elapsed_seconds']*ratio**3)))
  fitjob=submit(f'osc-fit-{index}',['learning',index],seconds,learningmem,cpus,dependency=tasks or None);alljobs+=tasks+[fitjob]
  vals=[]
  for chunk in range(math.ceil(len(split['validate'])/20)):
   vals.append(submit(f'osc-val-{index}-{chunk}',['validation',index,chunk],timing,memory,dependency=[fitjob]))
  alljobs+=vals
  save(C/f'model-submissions-{index}.json',dict(model=m['id'],train=tasks,fit=fitjob,validation=vals))
 finaljob=submit('osc-finalize',['finalize'],max(3600,lp['elapsed_seconds']*2),max(4096,memory),8,dependency=alljobs)
 save(C/'full-submission.json',dict(jobs=alljobs,finalize=finaljob,pilots=['24906','24907'],unlimited_array_concurrency=True,CPU_only=True))
 save(E/'completion.json',dict(done=False,status='full_submitted',jobs=alljobs,finalize_job=finaljob))
 print('SUBMITTED',len(alljobs),'numerical tasks; finalize',finaljob,flush=True)
if __name__=='__main__':advance()
