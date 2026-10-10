"""Lower-priority GPU work: submit only when node10 has free GPUs; never migrate."""
from slurm_utils import *
import re,time
state=subprocess.run(['scontrol','show','node','qdd10nb24a10g1'],capture_output=True,text=True,check=True).stdout
cfg=re.search(r'CfgTRES=.*?gres/gpu=(\d+)',state);alloc=re.search(r'AllocTRES=.*?gres/gpu=(\d+)',state);free=int(cfg.group(1))-(int(alloc.group(1)) if alloc else 0)
result=dict(node='qdd10nb24a10g1',free_gpu_before_submission=free,resource_evidence=state,estimates_reported_before_submission=True,jobs=[])
for j in json.loads((C/'extra-training-plan.json').read_text())[:max(0,min(4,free))]:
 jid=submit(Path(j['script']));result['jobs'].append(dict(j,job_id=jid,status='submitted'))
result['unsubmitted_count']=4-len(result['jobs']);result['status']='submitted_available_slots' if result['jobs'] else 'no_free_gpu_not_submitted'
(C/'extra-submission.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
