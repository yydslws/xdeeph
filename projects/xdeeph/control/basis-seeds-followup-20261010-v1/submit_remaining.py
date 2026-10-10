from slurm_utils import *
O=R/'results/summaries/basis-seeds-followup-20261010-v1'
submitted={}
pilot=json.loads((C/'wide-pilot-submission.json').read_text())['job_id']
p=script('ni-wide-all',f'{PY} {C}/wide_followup.py task NiBr2 "$SLURM_ARRAY_TASK_ID"',mem=20,array='1-719%4');submitted['NiBr2_wide']=submit(p,'afterok:'+pilot)
train=json.loads((C/'training-submission.json').read_text());dep='afterok:'+':'.join(j['job_id'] for j in train)
p=script('cri-wide-new',f'{PY} {C}/wide_followup.py task CrI3 "$SLURM_ARRAY_TASK_ID"',mem=20,array='0-319%2');submitted['CrI3_wide']=submit(p,dep)
p=script('cri-basis-report',f'{PY} {C}/report.py basis',cpus=1,mem=4);submitted['CrI3_report']=submit(p,'afterok:'+submitted['CrI3_wide'])
sensitivity=json.loads((C/'sensitivity-submission.json').read_text())['job_id']
p=script('ni-mechanism-pilot',f'{PY} {C}/mechanism.py task 0',mem=20);submitted['mechanism_pilot']=submit(p,'afterok:'+sensitivity+':'+pilot)
p=script('ni-mechanism-all',f'{PY} {C}/mechanism.py task "$SLURM_ARRAY_TASK_ID"',mem=20,array='1-31%2');submitted['mechanisms']=submit(p,'afterok:'+submitted['mechanism_pilot'])
p=script('ni-trajectory-report',f'{PY} {C}/report.py trajectories',cpus=1,mem=4);submitted['NiBr2_report']=submit(p,'afterok:'+submitted['NiBr2_wide']+':'+submitted['mechanisms'])
(C/'evaluation-submission.json').write_text(json.dumps(submitted,indent=2)+'\n')
