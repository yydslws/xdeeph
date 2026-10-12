import subprocess,json,pathlib,datetime,importlib.util
E=pathlib.Path(__file__).resolve().parent.parent;C=E/'control'
spec=importlib.util.spec_from_file_location('resume',E/'cpu-resume.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
assert not (C/'speedup-submission.json').exists()
def call(args):return subprocess.check_output(args,text=True).strip()
before=call(['squeue','-j','19595,19601,19602','-o','%.25i %.12T %.12M %R']);(C/'speedup-before-change.squeue.txt').write_text(before+'\n')
# Changing the executable to add local disk admission requires resubmission;
# scontrol resource-only updates cannot replace the stored batch script.
subprocess.run(['scontrol','hold','19602'],check=True)
subprocess.run(['scancel','--state=PENDING','19595','19601'],check=True)
after=call(['squeue','-r','-h','-j','19595,19601','-o','%i|%T|%R']);(C/'speedup-running-preserved.squeue.txt').write_text(after+'\n')
active={}
for line in after.splitlines():
 jid,state,node=line.split('|');assert state in ['RUNNING','COMPLETING'],line
 parent,index=jid.split('_');active.setdefault(parent,set()).add(int(index))
record=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),cancelled_pending_only=['19595','19601'],preserved_running=after,new_jobs=[],resource_file='speedup-resources.json',array_throttle=None,report_job='19602')
for category,parent in [('degrees','19595'),('bridge','19601')]:
 indices=[];done=[]
 for i,e in enumerate(r.load(C/('cpu-pending-'+category+'.json'))):
  if i in active.get(parent,set()):continue
  try:r.validate(pathlib.Path(e['path']),e);done.append(i)
  except (FileNotFoundError,AssertionError,KeyError):indices.append(i)
 record[category+'_skipped_complete']=done
 if not indices:continue
 args=['sbatch','--parsable','--partition=gpu','--exclude=qdd10nb24a01g1','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=24G','--time=04:00:00','--export=ALL,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp','--job-name=cri3-degrees-cpu-fast-'+category,'--array='+','.join(map(str,indices)),'--output='+str(E/('cpu-fast-'+category+'-%A_%a.out')),'--error='+str(E/('cpu-fast-'+category+'-%A_%a.err')),str(E/'cpu-speedup-job.sh'),category]
 jid=call(args).split(';')[0];record['new_jobs'].append(dict(group=category,job_id=jid,tasks=len(indices),indices=indices));r.save(C/'speedup-submission.json',record)
# Old arrays retain their running tasks, new arrays carry only the withdrawn pending tasks.
deps=['19595','19601']+[x['job_id'] for x in record['new_jobs']]
subprocess.run(['scontrol','update','JobId=19602','Dependency=afterany:'+':'.join(deps),'ReqNodeList=','ExcNodeList=qdd10nb24a01g1'],check=True)
subprocess.run(['scontrol','release','19602'],check=True)
record['report_dependencies']=deps;r.save(C/'speedup-submission.json',record)
print(json.dumps({k:v for k,v in record.items() if k!='new_jobs'},indent=2));print('NEW JOBS',[(x['group'],x['job_id'],x['tasks']) for x in record['new_jobs']])
