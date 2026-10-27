import json,subprocess,shlex,math,sys,time
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def submit(E,name,script,args=(),array=None,dep=None,mem='16G',hours=12,cpus=4):
 c=E/'control';path=c/(name+'.sbatch');path.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexec '+shlex.join(['/share/lws/environments/deeph/bin/python','-B',str(c/script),*map(str,args)])+'\n')
 cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+str(hours*60),'--exclude=qdd10nb24a01g1','--output='+str(E/'logs/%x-%A_%a.out'),'--error='+str(E/'logs/%x-%A_%a.err')]
 if array:cmd+=['--array='+array]
 if dep:cmd+=['--dependency=afterok:'+':'.join(map(str,dep))]
 cmd+=[str(path)]
 test=subprocess.run([cmd[0],'--test-only',*cmd[2:]],capture_output=True,text=True);(c/(name+'-preflight.log')).write_text(test.stdout+test.stderr);assert test.returncode==0,test.stderr
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0];save(c/('submission-'+job+'.json'),dict(job_id=job,cmd=cmd,unix=time.time()));print(name,job,flush=True);return job
if __name__=='__main__':
 models=json.loads((R/'experiments/onsite-shift-correction-20261017-v1/control/models.json').read_text());ms=[m for m in models if m['material']=='NiBr2' or m['id']=='CrI3-G160-long-seed42']
 official={'NiBr2-G96-long':'capacity-scan-gaussian-n96-long','NiBr2-G160-long':'capacity-scan-gaussian-n160-long','NiBr2-B16-long':'capacity-scan-bessel-n16-long','NiBr2-B20-long':'capacity-scan-bessel-n20-long'}
 for m in ms:
  if m['id'] in official:
   src=R/'checkpoints/NiBr2'/official[m['id']]/'model'
   if (src/'params'/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").exists():m['source_model']=str(src)
  src=Path(m['source_model']);assert (src/'params'/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").is_dir(),src
  assert (src/'states'/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").is_dir()
 save(C/'models.json',ms)
 jobs=[]
 for mi,m in enumerate(ms):
  split=json.loads(Path(m['split']).read_text())
  for kind in ['train','validate']:
   jobs.append(submit(E,f'shift-tv-{mi}-{kind}','worker.py',[mi,kind],array=f'0-{math.ceil(len(split[kind])/50)-1}',hours=12))
 final=submit(E,'shift-tv-report','worker.py',['aggregate'],dep=jobs,hours=4,mem='8G',cpus=1)
 save(C/'submission.json',dict(jobs=jobs,report_job=final,models=ms))
