from pathlib import Path
import subprocess,json,datetime
R=Path('/share/lws/projects/xdeeph');C=R/'experiments/nibr2-double-long-20261011-v1/control';J=R/'experiments/j-error-decomposition-20261012-v2/control'
a=json.loads((C/'checkpoint-integrity-20261013.json').read_text());assert a['all_readable']
assert '[done] Training completed!' in (C/'train-19000-4294967294.out').read_text()
count=len([r for r in a['checkpoints'] if not (r['kind']=='latest' and r['epoch']==1)]);assert count==15
record=dict(timestamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),training_job=19000,training_already_complete=True,root_dependency=None,CPU_only=True,concurrency_cap=None,array_throttle=None,actual_checkpoints=count,wide_tasks=20*count,mechanism_tasks=count,v2_tasks=count+5,reference_only_v2_tasks=5,jobs=[])
def submit(role,script,dependency=None,array=None,args=()):
 cmd=['sbatch','--parsable','--job-name=nibr2-double-repair-'+role,'--output='+str(C/('repair-'+role+'-%A-%a.out')),'--error='+str(C/('repair-'+role+'-%A-%a.err'))]
 if dependency:cmd+=['--dependency='+dependency]
 if array:cmd+=['--array='+array]
 cmd+=[str(script),*args]
 preview=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],text=True,capture_output=True)
 with (C/'repair-20261013-preflight.log').open('a') as f:f.write(role+'\n'+preview.stdout+preview.stderr)
 assert preview.returncode==0,(cmd,preview.stderr)
 p=subprocess.run(cmd,text=True,capture_output=True,check=True);job=p.stdout.strip().split(';')[0];assert job.isdigit(),p.stdout
 record['jobs'].append(dict(role=role,job_id=job,dependency=dependency,array=array,command=cmd))
 for c in [C,J]:(c/'repair-20261013-submission.json').write_text(json.dumps(record,indent=2))
 print(role,job,dependency,array,flush=True);return job
plan=submit('plan',C/'plan.sh')
evaljobs=[]
for i in range(5):evaljobs.append(submit('eval-'+str(i),C/'parallel.sh',dependency='afterok:'+plan,array=f'{i}-{count*21-1}:5'))
j=submit('j-v2',J/'double-long-repair.sbatch',dependency='afterok:'+plan,array=f'0-{count+5-1}',args=('worker',))
# The worker wrapper resolves SLURM_ARRAY_TASK_ID.
reduce=submit('j-reduce',J/'double-long-repair.sbatch',dependency='afterok:'+j,args=('reduce',))
summary=submit('summary',C/'summary.sh',dependency='afterok:'+':'.join(evaljobs+[reduce]))
record['summary_job']=summary
for c in [C,J]:(c/'repair-20261013-submission.json').write_text(json.dumps(record,indent=2))
