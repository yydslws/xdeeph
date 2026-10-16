import json,math,subprocess,sys
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];PY='/share/lws/environments/deeph-xlafix/bin/python'
models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
def save(p,x):p.write_text(json.dumps(x,indent=2))
def submit(name,command,cpus,mem,seconds,extra=None):
 p=C/(name+'.sbatch');p.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\nexport I_MPI_ROOT=/data/apps/intel/2025.3.1/mpi/2021.17 I_MPI_FABRICS=shm I_MPI_PIN=0\nexport LD_LIBRARY_PATH=/data/apps/intel/2025.3.1/mpi/2021.17/lib:/data/apps/intel/2025.3.1/mkl/2025.3/lib:/data/apps/intel/2025.3.1/compiler/2025.3/lib:${LD_LIBRARY_PATH:-}\nexport OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"\ncd '+str(R)+'\n/usr/bin/time -v '+command+'\n')
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1',f'--cpus-per-task={cpus}',f'--mem={mem}M',f'--time={math.ceil(seconds/60)}',f'--job-name={name}',f'--output={C}/{name}-%j.out',f'--error={C}/{name}-%j.err']+(extra or [])+[str(p)]
 return subprocess.check_output(args,text=True).strip().split(';')[0]
if sys.argv[1]=='gates':
 p=json.loads((E/'gates'/models[0]['id']/'receipt.json').read_text());assert p['passed'];res=dict(cpus=12,memory_MiB=math.ceil(p['peak_RSS_bytes']*1.5/2**20),time_seconds=math.ceil(p['elapsed_seconds']*1.5),scratch_reserve_bytes=math.ceil(p['peak_scratch_bytes']*1.5),pilot=p,formula='pilot measured peak/time x1.5; CPU 8x1.5')
 save(C/'gate-resources.json',res);jobs=[]
 for i in range(1,4):
  job=submit('cri3-gate-'+str(i),f'{PY} -B {C}/gate.py {i}',res['cpus'],res['memory_MiB'],res['time_seconds']);jobs.append(dict(model=models[i]['id'],job_id=job));save(C/'gate-submission.json',jobs)
 print(jobs)
elif sys.argv[1]=='tube-pilot':
 assert all(json.loads((E/'gates'/m['id']/'checks.json').read_text())['passed'] for m in models)
 job=submit('cri3-tube-pilot',f'{PY} -B {C}/bands_workflow.py controller 0 radial pilot',8,32768,14400);save(C/'tube-pilot-submission.json',dict(job_id=job));print(job)
elif sys.argv[1]=='tube-formal':
 p=json.loads((E/'inference'/models[0]['id']/'radial/receipt.json').read_text());k=p['results']['kpoint_pilot'];assert k['S_positive_definite']
 # Model setup/inference and a full eigensolve both measured within the pilot. Use its full peak conservatively for all models.
 res=dict(cpus=12,memory_MiB=math.ceil(p['peak_RSS_bytes']*1.5/2**20),time_seconds=math.ceil(p['elapsed_seconds']*1.5),scratch_reserve_bytes=math.ceil(p['peak_scratch_bytes']*1.5),pilot=p)
 kres=dict(cpus=12,memory_MiB=math.ceil(k['peak_RSS_bytes']*1.5/2**20),time_seconds=math.ceil(k['elapsed_seconds']*1.5),scratch_reserve_bytes=max(16*2**20,math.ceil(k['peak_scratch_bytes']*1.5)),pilot=k)
 save(C/'tube-resources.json',res);save(C/'k-resources.json',kres);jobs=[]
 for i,m in enumerate(models):
  for mag in ['radial','fm']:
   if i==0 and mag=='radial':continue
   job=submit('cri3-tube-'+str(i)+'-'+mag,f'{PY} -B {C}/bands_workflow.py controller {i} {mag}',res['cpus'],res['memory_MiB'],res['time_seconds']);jobs.append(dict(model=m['id'],mag=mag,job_id=job));save(C/'tube-submission.json',jobs)
 print(jobs)
elif sys.argv[1]=='kpoints':
 submitted=json.loads((C/'k-submission.json').read_text()) if (C/'k-submission.json').exists() else []
 res=json.loads((C/'k-resources.json').read_text())
 for i,m in enumerate(models):
  for mag in ['radial','fm']:
   if any(x['model']==m['id'] and x['mag']==mag for x in submitted):continue
   receipt=E/'inference'/m['id']/mag/'receipt.json'
   if not receipt.exists():continue
   r=json.loads(receipt.read_text());array='1-59' if r['pilot'] else '0-59';job=submit('cri3-k-'+str(i)+'-'+mag,f'{PY} -B {C}/bands_workflow.py worker {receipt}',res['cpus'],res['memory_MiB'],res['time_seconds'],['--nodelist='+r['node'],'--array='+array])
   clean=submit('cri3-clean-'+str(i)+'-'+mag,f'{PY} -B {C}/bands_workflow.py cleanup {receipt}',res['cpus'],res['memory_MiB'],max(60,res['time_seconds']),['--nodelist='+r['node'],'--dependency=afterany:'+job]);submitted.append(dict(model=m['id'],mag=mag,array_job_id=job,cleanup_job_id=clean,receipt=str(receipt)));save(C/'k-submission.json',submitted)
 print(submitted)
