from pathlib import Path
import json,hashlib,os,time,subprocess,shlex
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/synthetic-shift-task-vector-20261104-v1'; C=E/'control'
SRC=R/'experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36'
GRAPH=Path('/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
PYCPU='/share/lws/environments/deeph/bin/python'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def submit(name,script,args=(),gpu=False,dep=(),array=None,hours=12,mem=None,cpus=4):
 path=C/(name+'.sbatch'); tmp=E/'scratch'/name
 body='#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\n'
 if gpu:
  body+='export JAX_ENABLE_X64=0\nunset JAX_PLATFORMS JAX_PLATFORM_NAME\n'
  body+='export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false"\n'
  body+='export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code\n'
  body+='if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi\n'
 else:body+='export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1\n'
 body+='export TMPDIR='+shlex.quote(str(tmp))+'\nexport TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" XDG_CACHE_HOME="$TMPDIR/cache"\nmkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"\n'
 if gpu:body+='export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR='+shlex.quote(str(E/'cache/training'))+'\n'
 body+='exec '+shlex.join([('/share/lws/environments/deeph-xlafix/bin/python' if gpu else PYCPU),'-B',str(C/script),*map(str,args)])+'\n';path.write_text(body)
 cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task='+str(cpus),'--mem='+(mem or ('64G' if gpu else '16G')),'--time='+str(hours*60),'--exclude=qdd10nb24a01g1','--output='+str(E/'logs/%x-%A_%a.out'),'--error='+str(E/'logs/%x-%A_%a.err')]
 if gpu:cmd+=['--partition=gpu','--gres=gpu:1','--nodes=1','--ntasks=1']
 if dep:cmd+=['--dependency=afterany:'+':'.join(map(str,dep))]
 if array:cmd+=['--array='+array]
 cmd+=[str(path)];job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
 save(C/('submission-'+job+'.json'),dict(job_id=job,cmd=cmd,unix=time.time()));print(name,job,flush=True);return job
