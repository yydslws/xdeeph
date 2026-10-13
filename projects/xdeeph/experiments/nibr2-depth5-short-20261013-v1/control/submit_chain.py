from lib import *
import subprocess,datetime
pilot=load(E/'control/pilot-comparison.json');assert pilot['done'] and pilot['pilot_agrees'];receipt=load(E/'pilot/G96-3block-short-seed42-best/receipt.json');assert receipt['status']=='done' and receipt['scratch_deleted'] and receipt['source_unchanged']
v=load(E/'control/submission.json');assert not any(j['role']=='plan' for j in v['jobs']);train=next(j['job_id'] for j in v['jobs'] if j['role']=='train');gate=os.environ.get('SLURM_JOB_ID');estimate=load(E/'control/space-estimate.json');print('新增 /share 上界',estimate['share_new_upper_GiB'],'GiB',flush=True);assert estimate['passes']
def submit(role,args,program,program_args,dependency):
 cmd=['sbatch','--parsable','--job-name=depth5-'+role,'--output='+str(E/'control/%x-%A-%a.log'),'--error='+str(E/'control/%x-%A-%a.err'),*args]
 if dependency:cmd+=['--dependency='+dependency]
 cmd += [str(E/'control/cpu.sbatch'),program,*program_args]
 check=subprocess.run([cmd[0],'--test-only',*cmd[2:]],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(E/'control'/f'{role}-test-only.log').write_text(check.stdout);assert check.returncode==0
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0];v['jobs'].append(dict(role=role,job_id=job,dependency=dependency,command=cmd,node_request='Slurm chooses; CPU only',submitted_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()));save(E/'control/submission.json',v);print(role,job,dependency,flush=True);return job
plan=submit('plan',[],'control/plan_evaluation.py',[],f'afterok:{train}'+(':'+gate if gate else ''))
evaljob=submit('evaluation',['--array=0-1'],'control/evaluate.py',['depth5','${SLURM_ARRAY_TASK_ID}'],f'afterok:{plan}')
baseline=submit('baselines',['--array=1-2'],'control/evaluate.py',['baseline','${SLURM_ARRAY_TASK_ID}'],f'afterok:{plan}')
summary=submit('summary',[],'control/report.py',['--final'],f'afterok:{evaljob}:{baseline}')
subprocess.run(['/share/lws/environments/deeph/bin/python','-B',str(E/'control/report.py')],check=True)
