import subprocess,json,datetime
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control')
assert json.loads((C/'pilot-complete.json').read_text())['passed']
assert json.loads((C/'preflight.json').read_text())['passed']
assert json.loads((C/'space-estimate.json').read_text())['total_GiB']<=20
assert not (C/'submission.json').exists(),'Refuse duplicate submission'
result=dict(timestamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),jobs=[])
def submit(name,dep=None,array=None):
 cmd=['sbatch','--parsable','--job-name=nibr2-double-'+name,'--output='+str(C/(name+'-%A-%a.out')),'--error='+str(C/(name+'-%A-%a.err'))]
 if dep:cmd+=['--dependency=afterok:'+dep]
 if array:cmd+=['--array='+array]
 cmd+=[str(C/(name+'.sh'))]
 test=subprocess.run(cmd[:1]+['--test-only']+cmd[2:],text=True,capture_output=True);assert test.returncode==0,test.stderr
 p=subprocess.run(cmd,text=True,capture_output=True);assert p.returncode==0,p.stderr;jid=p.stdout.strip().split(';')[0]
 result['jobs'].append(dict(role=name,job_id=jid,dependency='afterok:'+dep if dep else None,array=array,command=cmd,test_only=dict(stdout=test.stdout,stderr=test.stderr),requested_node='qdd10nb24a02g1' if name=='train' else 'qdd10nb24a10g1'))
 (C/'submission.json').write_text(json.dumps(result,indent=2));return jid
train=submit('train');plan=submit('plan',train);wide=submit('wide',train+':'+plan,'0-319%1');mechanism=submit('mechanism',train+':'+plan+':'+wide,'0-15%1');summary=submit('summary',wide+':'+mechanism)
print(json.dumps(result,indent=2))
