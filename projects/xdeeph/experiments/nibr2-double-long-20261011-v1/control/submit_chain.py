import subprocess,json,datetime
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control')
assert json.loads((C/'pilot-complete.json').read_text())['passed']
assert json.loads((C/'preflight.json').read_text())['passed']
assert json.loads((C/'space-estimate.json').read_text())['total_GiB']<=20
assert not (C/'submission.json').exists(),'Refuse duplicate submission'
result=dict(timestamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),jobs=[])
def submit(name,dep=None,array=None,node=None,script=None):
 cmd=['sbatch','--parsable','--job-name=nibr2-double-'+name,'--output='+str(C/(name+'-%A-%a.out')),'--error='+str(C/(name+'-%A-%a.err'))]
 if node:cmd+=['--nodelist='+node]
 if dep:cmd+=['--dependency=afterok:'+dep]
 if array:cmd+=['--array='+array]
 cmd+=[str(C/((script or name)+'.sh'))]
 test=subprocess.run(cmd[:1]+['--test-only']+cmd[2:],text=True,capture_output=True);assert test.returncode==0,test.stderr
 p=subprocess.run(cmd,text=True,capture_output=True);assert p.returncode==0,p.stderr;jid=p.stdout.strip().split(';')[0]
 result['jobs'].append(dict(role=name,job_id=jid,dependency='afterok:'+dep if dep else None,array=array,command=cmd,test_only=dict(stdout=test.stdout,stderr=test.stderr),requested_node=node or ('qdd10nb24a02g1' if name=='train' else 'qdd10nb24a10g1')))
 (C/'submission.json').write_text(json.dumps(result,indent=2));return jid
train=submit('train');plan=submit('plan',train)
nodes=[('qdd10nb24a02g1',2),('qdd10nb24a03g1',2),('qdd10nb24a04g1',2),('qdd10nb24a09g1',2),('qdd10nb24a10g1',1)]
evaluation=[]
for shard,(node,concurrency) in enumerate(nodes):
 evaluation.append(submit('eval-'+node,train+':'+plan,f'{shard}-335:{len(nodes)}%{concurrency}',node=node,script='parallel'))
summary=submit('summary',':'.join(evaluation))
print(json.dumps(result,indent=2))
