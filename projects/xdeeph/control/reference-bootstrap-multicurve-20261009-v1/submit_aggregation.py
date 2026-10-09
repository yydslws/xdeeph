from tasklib import *
import subprocess
def main():
    rr=read(C/'submissions.json');result=[]
    for mode,selected in [('current',[r for r in rr if r['dependency'] is None]),('full',rr)]:
        dest=OUT/'aggregation-jobs'/mode;dest.mkdir(parents=True);script=f'''#!/bin/bash
#SBATCH --job-name=multicurve-{mode}-report
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output={dest}/slurm-%j.out
#SBATCH --error={dest}/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR={dest}/matplotlib
/share/lws/environments/deeph/bin/python {C}/aggregate.py {mode}
'''
        path=dest/'submit.sh';path.write_text(script);dependency='afterok:'+':'.join(r['job_id'] for r in selected)
        check=subprocess.run(['sbatch','--test-only',str(path)],capture_output=True,text=True);assert check.returncode==0,check.stderr
        submitted=subprocess.run(['sbatch','--parsable','--dependency='+dependency,str(path)],capture_output=True,text=True);assert submitted.returncode==0,submitted.stderr
        r=dict(mode=mode,job_id=submitted.stdout.strip().split(';')[0],dependency=dependency,CPU_only=True,report_directory=str(OUT/('current-results' if mode=='current' else 'completed-results')));result.append(r);print(json.dumps(r),flush=True)
    save(C/'aggregation-submissions.json',result)
if __name__=='__main__':main()
