import json,subprocess,shlex
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');p=json.loads((C/'energy-submission.json').read_text());out=[]
for m in p['models']:
    dest=Path(m['jobs']['circle']['directory']).parent/'analysis-job';dest.mkdir()
    cmd=shlex.join(['/share/lws/environments/deeph/bin/python',str(C/'analyze_energy.py'),'circle',m['run_id']])
    text=f'''#!/bin/bash
#SBATCH --job-name=energy-spectra-{m['label']}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --chdir={dest}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
{cmd}
'''
    script=dest/'submit.sh';script.write_text(text)
    jid=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+m['jobs']['circle']['job_id'],str(script)],text=True).strip()
    out.append({'run_id':m['run_id'],'label':m['label'],'job_id':jid,'afterok':m['jobs']['circle']['job_id'],'script':str(script)});(C/'circle-analysis-submission.json').write_text(json.dumps(out,indent=2)+'\n');print(m['label'],jid,flush=True)
