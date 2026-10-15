"""Submit the conditional CPU coordinator only after measured pilot success."""
import json,math,subprocess
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-spiral-energy-20261016-v1';C=E/'control'
assert not (C/'initial-submission.json').exists(), 'Coordinator already submitted; inspect existing jobs'
p=json.loads((E/'completion.json').read_text());checks=json.loads((E/'checks.json').read_text())
assert p['status']=='pilot_checks_passed' and p['sha256']['unchanged']
assert len(checks['Br'])==4 and len(checks['consistency'])==12 and all(v['passed'] for k in ['Br','consistency'] for v in checks[k])
resources=dict(cpus=math.ceil(p['allocated_cpus']*1.5),memory_GiB=math.ceil(p['peak_process_tree_rss_bytes']*1.5/2**30),time_minutes=math.ceil(p['elapsed_seconds']*1.5/60),scratch_reserve_bytes=math.ceil(p['peak_local_bytes']*1.5),factor=1.5,source_pilot_job=p['job_id'],source_pilot_elapsed_seconds=p['elapsed_seconds'],source_pilot_peak_process_tree_rss_bytes=p['peak_process_tree_rss_bytes'],source_pilot_peak_local_bytes=p['peak_local_bytes'],largest_cell='control/pilot-largest-cell.json')
(C/'formal-resources.json').write_text(json.dumps(resources,indent=2)+'\n')
script=C/'initial.sbatch';script.write_text(f'''#!/bin/bash
#SBATCH --job-name=nibr2-spiral-initial
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task={resources['cpus']}
#SBATCH --mem={resources['memory_GiB']}G
#SBATCH --time={resources['time_minutes']}
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -euo pipefail
cd {R}
exec >{C}/initial-${{SLURM_JOB_ID}}.out 2>{C}/initial-${{SLURM_JOB_ID}}.err
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS={resources['cpus']}
exec /share/lws/environments/deeph-xlafix/bin/python -B {C}/formal.py initial
''')
job=subprocess.check_output(['sbatch','--parsable','--output=/dev/null','--error=/dev/null',str(script)],text=True).strip().split(';')[0];(C/'initial-submission.json').write_text(json.dumps(dict(job_id=job,resources=resources),indent=2)+'\n');print(job)
