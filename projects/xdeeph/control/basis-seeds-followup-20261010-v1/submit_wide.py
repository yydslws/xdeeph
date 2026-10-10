from slurm_utils import *
O=R/'results/summaries/basis-seeds-followup-20261010-v1';models=json.loads((O/'models-plan.json').read_text())
p=script('ni-wide-pilot',f'{PY} {C}/wide_followup.py task NiBr2 0',mem=20)
j=submit(p);(C/'wide-pilot-submission.json').write_text(json.dumps(dict(job_id=j,script=str(p)),indent=2)+'\n')
