import json,subprocess,shutil,tomllib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');C=R/'experiments/nibr2-double-long-20261011-v1/control';D=C/'training';old=R/'control/basis-seeds-followup-20261010-v1'
# Isolate input-side automatic JIT cache without changing the read-only graph/dataset.
inputs=D/'inputs';inputs.mkdir(exist_ok=True)
for p in (R/'code/NiBr2').iterdir():
 if p.name in ['graph'] or p.name.startswith('orbital'):
  q=inputs/p.name
  if not q.exists():q.symlink_to(p.resolve(),target_is_directory=p.is_dir())
assert (inputs/'graph').is_dir()
(inputs/'.jax_jit_cache').symlink_to(C/'training-jax-cache',target_is_directory=True)
p=D/'config.toml';p.write_text(p.read_text().replace('inputs_dir = "/share/lws/projects/xdeeph/code/NiBr2"',f'inputs_dir = "{inputs}"'))
guard=(old/'extra_train_guard.py').read_text().replace("config['data']['outputs_dir']=base['data']['outputs_dir']", "config['data']['outputs_dir']=base['data']['outputs_dir']\nassert Path(config['data']['inputs_dir']).joinpath('graph').resolve()==Path(base['data']['inputs_dir']).joinpath('graph').resolve()\nconfig['data']['inputs_dir']=base['data']['inputs_dir']")
(C/'train_guard.py').write_text(guard);p=C/'train.sh';p.write_text(p.read_text().replace(str(old/'extra_train_guard.py'),str(C/'train_guard.py')))
pre=json.loads((C/'preflight.json').read_text());pre['input_isolation']=dict(path=str(inputs),graph_target=str((inputs/'graph').resolve()),purpose='Only new per-run cache writes; identical original read-only graph');(C/'preflight.json').write_text(json.dumps(pre,indent=2,ensure_ascii=False))
# Every process runs in the experiment directory; job output is requested here too (site may redirect).
header=f'''#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir={C}
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH={R}/control/energy-validation-20261009-v1/runtime-deps:{R}/code
'''
for name,cmd in [('plan',f'/share/lws/environments/deeph/bin/python -B {C}/evaluate.py plan'),('wide',f'/share/lws/environments/deeph/bin/python -B {C}/evaluate.py wide "${{SLURM_ARRAY_TASK_ID}}"'),('mechanism',f'/share/lws/environments/deeph/bin/python -B {C}/evaluate.py mechanism "${{SLURM_ARRAY_TASK_ID}}"'),('summary',f'/share/lws/environments/deeph/bin/python -B {C}/summarize.py')]:
 (C/(name+'.sh')).write_text(header+f'exec {cmd}\n')
# Numeric decision thresholds recorded before training.
(C/'interpretation-plan.json').write_text(json.dumps(dict(reference='three NiBr2 G96 long seed42/43/44 terminal ratios',clearly_closer_to_one='distance to 1 at least 0.05 smaller than closest long terminal',still_rising='positive least-squares slope of last three periodic points and positive last increment',plateau='within long terminal range +/- 0.05 and last-three range <= 0.02',DTR='report independently, never use for J classification',epoch_alignment='both absolute epoch and epoch / actual total epoch'),ensure_ascii=False,indent=2))
rec={}
for name,cmd in [('dry-run',['/share/lws/environments/deeph-xlafix/bin/deeph','train','--help']),('test-only',['sbatch','--test-only',str(C/'train.sh')])]:
 p=subprocess.run(cmd,text=True,capture_output=True);rec[name]=dict(command=cmd,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);assert p.returncode==0,p.stderr
(C/'train-checks.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec))
