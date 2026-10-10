"""Idempotent lower-priority gate, only free node10 GPUs, retry unfinished submissions."""
from slurm_utils import *
import re,fcntl,datetime
with (C/'extra-resource-gate.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 receipt=C/'extra-submission.json'
 result=json.loads(receipt.read_text()) if receipt.exists() else dict(node='qdd10nb24a10g1',estimates_reported_before_submission=True,jobs=[],checks=[])
 plan=json.loads((C/'extra-training-plan.json').read_text());submitted={j['name'] for j in result['jobs']}
 pending=[j for j in plan if j['name'] not in submitted]
 state=subprocess.run(['scontrol','show','node','qdd10nb24a10g1'],capture_output=True,text=True,check=True).stdout
 cfg=re.search(r'CfgTRES=.*?gres/gpu=(\d+)',state);alloc=re.search(r'AllocTRES=.*?gres/gpu=(\d+)',state)
 free=int(cfg.group(1))-(int(alloc.group(1)) if alloc else 0)
 check=dict(timestamp=datetime.datetime.now().isoformat(),free_gpu=free,resource_evidence=state,jobs=[])
 for j in pending[:max(0,min(len(pending),free))]:
  jid=submit(Path(j['script']));entry=dict(j,job_id=jid,status='submitted')
  result['jobs'].append(entry);check['jobs'].append(jid)
  result['unsubmitted_count']=len(plan)-len(result['jobs'])
  receipt.write_text(json.dumps(result,indent=2)+'\n')
 result['unsubmitted_count']=len(plan)-len(result['jobs'])
 result['status']='all_submitted' if not result['unsubmitted_count'] else 'waiting_for_node10_free_gpu'
 if result['unsubmitted_count']:
  cmd=['sbatch','--parsable','--begin=now+15minutes',str(C/'extra-resource-gate.sh')]
  jid=subprocess.run(cmd,capture_output=True,text=True,check=True).stdout.strip();check['retry_job_id']=jid
 result.setdefault('checks',[]).append(check);receipt.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2),flush=True)
