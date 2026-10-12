from onsite_lib import *
import subprocess,shutil
v=load(E/'submission-estimate.json');v['share_free_GiB']=shutil.disk_usage('/share').free/2**30
print('提交前 /share 空间估算：',json.dumps(v,ensure_ascii=False,indent=2),flush=True);assert v['estimated_share_GiB']<=20,'超过20GiB，停止提交';assert not (E/'submission-retry1.json').exists()
def submit(name,entry,array=None,dep=None):
 script=E/'control'/f'{name}.sbatch';script.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexport MPLCONFIGDIR='+str(E/'control/mpl')+'\nexec /share/lws/environments/deeph/bin/python -B '+str(E/'control'/entry)+'\n')
 cmd=['sbatch','--parsable','--partition=gpu','--cpus-per-task=4','--mem=32G','--exclude=qdd10nb24a01g1','--error='+str(E/'control'/(name+'-%A-%a.err')),'--time=24:00:00','--chdir='+str(R),'--job-name=ni3d-onsite-'+name,'--output='+str(E/'control'/(name+'-%A-%a.log'))]
 if array:cmd+=['--array='+array]
 if dep:cmd+=['--dependency=afterok:'+dep]
 cmd+=[str(script)];job=subprocess.check_output(cmd,text=True).strip().split(';')[0];return dict(job_id=job,command=cmd,CPU_only=True,cpus=4)
assert load(E/'preflight-geometry.json')['features_valid']
v['jobs']={};v['jobs']['validation']=submit('validation','validate.py');save(E/'submission-retry1.json',v)
v['jobs']['inference']=submit('inference','worker.py "$SLURM_ARRAY_TASK_ID"',array='0-6',dep=v['jobs']['validation']['job_id']);save(E/'submission-retry1.json',v)
v['jobs']['report']=submit('report','report.py',dep=v['jobs']['inference']['job_id']);save(E/'submission-retry1.json',v)
print(json.dumps(v['jobs'],ensure_ascii=False,indent=2),flush=True)
