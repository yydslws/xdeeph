import json,subprocess,shutil,shlex
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');p=json.loads((C/'energy-plan.json').read_text());remaining=[]
for m in p['models']:
 job=Path(m['jobs']['circle']['directory']);r=json.loads((job/'runtime.json').read_text())
 if 'finished' in r:continue
 assert not list((job/'outputs').rglob('hamiltonian_pred.h5'));remaining.append(m)
assert len(remaining)==5
subprocess.run(['scancel',*[m['jobs']['circle']['job_id'] for m in remaining],*[m['jobs']['circle_analysis']['job_id'] for m in remaining]],check=True)
shutil.copy2(C/'energy-plan.json',C/'energy-plan-gpu-cachewarm.json')
for m in remaining:
 old=m['jobs']['circle'];root=Path(old['directory']).parent;dest=root/'job-cpu';dest.mkdir();(dest/'inputs').mkdir();(dest/'inputs/graph').symlink_to(Path(p['circle_graph']).parent,target_is_directory=True)
 config=(Path(old['directory'])/'config.toml').read_text().replace(old['directory'],str(dest)).replace('device = "gpu*1"','device = "cpu"');(dest/'config.toml').write_text(config)
 cache=Path(p['root'])/'shared-jax-cache/validation'/m['label'].rsplit('-',1)[0]
 cmd=shlex.join(['/share/lws/environments/deeph-xlafix/bin/python',str(C/'infer_local_cache.py'),'infer','--config',str(dest/'config.toml'),'--receipt',str(dest/'runtime.json')])+'\n'+shlex.join(['/share/lws/environments/deeph/bin/python',str(C/'analyze_energy.py'),'circle',m['run_id']])
 script=f'''#!/bin/bash
#SBATCH --job-name=energy-cpu-circle-{m['label']}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir={dest}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
export JAX_COMPILATION_CACHE_DIR={cache}
export PYTHONPATH={C}/runtime-deps:/share/lws/projects/xdeeph/code
{cmd}
'''
 (dest/'submit.sh').write_text(script)
 jid=subprocess.check_output(['sbatch','--parsable',str(dest/'submit.sh')],text=True).strip();m['jobs']['circle']={'directory':str(dest),'script':str(dest/'submit.sh'),'job_id':jid,'previous_attempt_preserved':old,'previous_attempt_predictions':0,'device':'cpu'};m['jobs']['circle_analysis']={'same_job_id':jid}
 print(m['label'],jid,flush=True)
(C/'energy-plan.json').write_text(json.dumps(p,indent=2)+'\n');(C/'energy-submission-cpu-completion.json').write_text(json.dumps(p,indent=2)+'\n')
