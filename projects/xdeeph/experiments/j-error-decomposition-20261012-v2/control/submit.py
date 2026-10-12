from tasklib import *
import subprocess
sizes=load(R/'control/storage-slim-20261011/v2/measured-sizes.json')['NiBr2']['stats_only_bytes'];n=len(load(E/'all-models.json'));extra=16;sensitivity_bytes=sum(p.stat().st_size for p in (M/'sensitivities').glob('*.npy'));estimate=(n+extra)*300*sizes+sensitivity_bytes+2*2**30
v=dict(storage_mode='stats-only',models_now=n,double_long_checkpoints_upper_bound=extra,structures=300,estimated_persistent_GiB=estimate/2**30,node_local_peak_per_task_GiB=14,limit_GiB=20,allowed=estimate<=20*2**30,CPU_only=True,measurement=str(R/'control/storage-slim-20261011/v2/measured-sizes.json'))
save(E/'submission-estimate.json',v);print(json.dumps(v),flush=True);assert v['allowed'],'超过20 GiB，停止提交'
assert not (E/'submission.json').exists()
def submit(name,py,cpus=8,array=None,dep=None,time='12:00:00'):
 script=E/'control'/f'{name}.sbatch';script.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexec /share/lws/environments/deeph/bin/python -B '+str(E/'control'/py)+'\n')
 cmd=['sbatch','--parsable','--partition=gpu','--cpus-per-task='+str(cpus),'--mem=64G','--time='+time,'--chdir='+str(R),'--job-name=j-error-v2-'+name,'--output='+str(E/'control'/(name+'-%A-%a.log'))]
 if array:cmd+=['--array='+array]
 if dep:cmd+=['--dependency=afterok:'+dep]
 cmd+=[str(script)];job=subprocess.check_output(cmd,text=True).strip().split(';')[0];return dict(job_id=job,dependency='afterok:'+dep if dep else None,command=cmd)
v['jobs']={};v['jobs']['sensitivity']=submit('sensitivity','sensitivity.py');save(E/'submission.json',v)
v['jobs']['inference']=submit('inference','worker.py "$SLURM_ARRAY_TASK_ID"',array=f'0-{n-1}%8',dep=v['jobs']['sensitivity']['job_id']);save(E/'submission.json',v)
v['jobs']['analysis']=submit('analysis','finalize.py',cpus=4,dep=v['jobs']['inference']['job_id']);save(E/'submission.json',v)
v['jobs']['double_long']=submit('double-long','double_long.py',cpus=8,dep='19002:'+v['jobs']['sensitivity']['job_id'],time='7-00:00:00');save(E/'submission.json',v)
print(json.dumps(v,indent=2))
