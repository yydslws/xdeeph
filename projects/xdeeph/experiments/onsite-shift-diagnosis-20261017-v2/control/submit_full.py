"""Submit actual CPU jobs; full work released only after both v1 reproduction gates."""
import sys,json,subprocess,math,time,shlex
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';PY='/share/lws/environments/deeph/bin/python';V=R/'experiments/onsite-shift-correction-20261017-v1'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def submit(name,script,args=(),seconds=3600,mem=10000,dep=None,array=None,afterany=False):
 path=C/(name+'.sbatch');cmd=[PY,'-B',str(C/script),*map(str,args)]
 path.write_text('#!/bin/bash\nset -euo pipefail\nexport CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\nexec '+shlex.join(cmd)+'\n')
 command=['sbatch','--parsable','--job-name='+name,'--cpus-per-task=8','--mem='+str(mem)+'M','--time='+str(math.ceil(seconds/60)),'--exclude=qdd10nb24a01g1','--kill-on-invalid-dep=yes','--output='+str(E/'logs/%x-%A_%a.out'),'--error='+str(E/'logs/%x-%A_%a.err')]
 if dep:command+=['--dependency='+('afterany:' if afterany else 'afterok:')+':'.join(dep)]
 if array:command+=['--array='+array]
 command.append(str(path));job=subprocess.check_output(command,text=True).strip().split(';')[0];assert job.isdigit()
 save(C/f'submission-{job}.json',dict(job_id=job,name=name,script=script,args=list(args),dependencies=dep,array=array,memory_MiB=mem,cpus=8,time_seconds=seconds,GPU_requested=False,submitted_unix=time.time()))
 print(name,job,flush=True);return job

def pilots():
 jobs=[submit('osd-pilot-'+str(i),'diagnosis_full.py',['pilot',i],seconds=7200) for i in [0,6]]
 save(C/'pilot-submission.json',dict(jobs=jobs))
 save(E/'completion.json',dict(done=False,status='pilot_running',pilot_jobs=jobs))
 (E/'report.md').write_text('A：尚未完成 CrI3 几何/磁构型诊断，不能作结论。\nB：尚未完成 oracle 后误差分解，不能判定前两类。\nC：尚未完成 SOC 特征评估，不能判定有效。\n\n已预注册 control/predeclared.md；两个 CPU pilot 已实际提交，须先复现 v1 未校正及 oracle 到 1e-8。\n')

def advance():
 assert not (C/'full-submission.json').exists(),'Full workflow already submitted'
 ms=load(V/'control/models.json')
 for i in [0,6]:assert load(E/'models'/ms[i]['id']/('pilot-rank-tasks' if i==6 else 'pilot-tasks')/'000/comparison.json')['passed']
 # Learning cost measured in v1: ~0.5h Ni and ~5.5h Cr, reserve 1.5x.
 alljobs=[];records=[]
 for i,m in enumerate(ms):
  split=load(m['split']);n=math.ceil(len(split['validate'])/20)
  lr=load(V/'models'/m['id']/'learning/resources.json');factor=1.5*(5/4 if i<6 else 1/4)
  fit=submit('osd-fit-'+str(i),'diagnosis_full.py',['learning',i],seconds=max(3600,math.ceil(lr['elapsed_seconds']*factor)),mem=max(4096,math.ceil(lr['peak_RSS_bytes']*2/2**20)))
  label=None;means=None
  if i>=6:
   label=submit('osd-label-'+str(i),'diagnosis_full.py',['labels',i],seconds=7200,array='0-'+str(n-1));alljobs.append(label)
   means=submit('osd-means-'+str(i),'diagnosis_full.py',['means',i],seconds=1800,mem=4096,dep=[fit,label]);alljobs.append(means)
  evaljob=submit('osd-eval-'+str(i),'diagnosis_full.py',['evaluate',i],seconds=43200 if i>=6 else 10800,dep=[means or fit],array='0-'+str(n-1))
  alljobs.extend([fit,evaljob]);records.append(dict(model=m['id'],learning=fit,labels=label,means=means,evaluate=evaljob))
 final=submit('osd-final','finish_full.py',seconds=14400,mem=10000,dep=alljobs,afterany=True)
 save(C/'full-submission.json',dict(models=records,jobs=alljobs,finalize=final,CPU_only=True,unlimited_array_concurrency=True))
 save(E/'completion.json',dict(done=False,status='full_submitted',jobs=alljobs,finalize_job=final))
if __name__=='__main__':
 try:
  assert sys.argv[1]=='advance','Existing pilots must be reused'
  advance()
 except Exception as exc:
  save(C/'advance-error.json',dict(error=repr(exc)))
  save(E/'completion.json',dict(done=False,status='advance_failed',error=repr(exc)))
  raise
