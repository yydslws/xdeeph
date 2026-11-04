import json,subprocess,shlex,math,sys,time
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def submit(E,name,script,args=(),array=None,dep=None,mem='16G',hours=12,cpus=4,dep_type='afterok'):
 c=E/'control';path=c/(name+'.sbatch');path.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexec '+shlex.join(['/share/lws/environments/deeph/bin/python','-B',str(c/script),*map(str,args)])+'\n')
 cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+str(hours*60),'--exclude=qdd10nb24a01g1','--output='+str(E/'logs/%x-%A_%a.out'),'--error='+str(E/'logs/%x-%A_%a.err')]
 if array:cmd+=['--array='+array]
 if dep:cmd+=['--dependency='+dep_type+':'+':'.join(map(str,dep))]
 cmd+=[str(path)]
 test=subprocess.run([cmd[0],'--test-only',*cmd[2:]],capture_output=True,text=True);(c/(name+'-preflight.log')).write_text(test.stdout+test.stderr);assert test.returncode==0,test.stderr
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0];save(c/('submission-'+job+'.json'),dict(job_id=job,cmd=cmd,unix=time.time()));print(name,job,flush=True);return job
