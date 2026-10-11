import os,sys,json,shlex,subprocess,importlib.util
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');D=R/'experiments/seed-ensemble-20261011-v1';C=D/'control';V=R/'control/storage-slim-20261011/v2';sys.path.insert(0,str(C));import ensemble as e
save=e.save

def gate(tasks,name):
 # Execute existing v2 submit.main's complete-batch estimator and 20GiB refusal.
 s=importlib.util.spec_from_file_location('slim_submission_gate',V/'submit.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.B=C
 save(C/'measured-sizes.json',e.js(V/'measured-sizes.json'))
 class Resolver:
  def resolve(self,protocol,material,index):
   t=tasks[index];return dict(model=t['id'],structure_id=t['sid']),None,None,None,None
 m.module=lambda name:Resolver();prior=sys.argv;sys.argv=['submit.py','wide','--protocol','basis','--material','NiBr2','--indices',*[str(i) for i in range(len(tasks))],'--record',name]
 try:m.main()
 finally:sys.argv=prior
 record=e.js(C/name);assert record['allowed'] and not record['confirmed'] and record['estimate_bytes']<=20*2**30
 record['ensemble_tasks']=tasks;record['local_peak_GiB_wide']=18;record['local_peak_GiB_mechanism']=20;record['local_concurrency_per_node']=1;record['storage_entry']=str(V);record['adapter']='reuse v2 submit.py estimator; material forced NiBr2 for conservative max stats size across batch; node-local only; no raw failure copies to share';save(C/name,record);return record

def sbatch(script,args,dep=None,array=None,name='ensemble',hours='04:00:00'):
 cmd=['sbatch','--parsable','--partition=gpu','--nodelist=qdd10nb24a10g1','--nodes=1','--cpus-per-task=4','--mem=32G','--time='+hours,'--chdir='+str(R),'--job-name='+name,'--output='+str(C/'%x-%A_%a.out'),'--error='+str(C/'%x-%A_%a.err')]
 if dep:cmd.append('--dependency='+dep)
 if array:cmd.append('--array='+array)
 cmd += [str(script),*map(str,args)]
 job=subprocess.check_output(cmd,text=True).strip();return dict(job_id=job,dependency=dep,command=cmd)

def pilots():
 co=e.js(C/'plan.json');ix=[i for i,q in enumerate(co) if not q['training_dependency']];tasks=[dict(id=co[i]['id']+'-pilot',combo=i,sid=co[i]['structures'][0],mode='pilot') for i in ix];gate(tasks,'pilot-estimate.json');save(C/'pilot-tasks.json',tasks)
 rec=sbatch(C/'run.sh',['pilot-tasks.json'],array=f'0-{len(tasks)-1}%1',name='ensemble-pilot',hours='02:00:00');save(C/'pilot-submission.json',rec);print('PILOT_SUBMITTED',rec['job_id'],flush=True)
 # Completion orchestrator runs only after all pilots, validates per-field comparison receipts, then submits full batches.
 follow=sbatch(C/'finalize-pilot.sh',[],dep='afterok:'+rec['job_id'],name='ensemble-pilot-gate',hours='00:15:00');save(C/'pilot-gate-submission.json',follow)

def full():
 from parallel_submit import full as parallel_full
 return parallel_full()

def archived_serial_full():
 co=e.js(C/'plan.json');pilot=e.js(C/'pilot-tasks.json')
 for t in pilot:
  p=e.js(D/'pilot'/co[t['combo']]['id']/t['sid']/'pilot-pass.json');assert p['done'] and p['all_fields_equal'] and p['max_linearity_abs_error']<=1e-12
 tasks=[]
 for i,q in enumerate(co):
  for sid in q['structures']:tasks.append(dict(id=q['id'],combo=i,sid=sid,mode='wide',dependency=q['training_dependency']))
  if q['material']=='NiBr2':
   # Estimator accounts for all 300 mechanism structures and four statistics streams.
   for sid in map(str,range(300)):tasks.append(dict(id=q['id']+'-mechanism',combo=i,sid=sid,mode='mechanism-estimate',dependency=None))
 # Four streams (3 individuals+ensemble): conservative v2 per-structure receipt footprint.
 expanded=[dict(t,id=t['id']+'-'+str(k)) for t in tasks for k in range(4)]
 gate(expanded,'full-estimate.json')
 records=[]
 ready=[t for t in tasks if t['mode']=='wide' and t['dependency'] is None];save(C/'ready-wide-tasks.json',ready)
 rec=sbatch(C/'run.sh',['ready-wide-tasks.json'],array=f'0-{len(ready)-1}%1',name='ensemble-ready',hours='02:00:00');records.append(dict(rec,group='ready',tasks=len(ready)));previous=rec['job_id']
 for i in [0,1]:
  name=f'mechanism-{i}-tasks.json';save(C/name,[dict(id=co[i]['id'],combo=i,mode='mechanism',sid='all300')])
  rec=sbatch(C/'run.sh',[name],dep='afterany:'+previous,name='ensemble-ni-physics',hours='08:00:00');records.append(dict(rec,group='mechanism',combo=co[i]['id']));previous=rec['job_id']
 probe=subprocess.run(['scontrol','show','job','18235'],text=True,capture_output=True);desc=probe.stdout+probe.stderr;(C/'dependency-18235.txt').write_text(desc)
 start=(C/'dependency-18235-start.txt').read_text();assert 'bsfresh-CrI3-B16-long-seed44' in start and 'DependencyNeverSatisfied' not in start
 dependency='afterany:'+previous
 if probe.returncode==0 and 'JobState=COMPLETED' not in desc:
  assert 'bsfresh-CrI3-B16-long-seed44' in desc and 'DependencyNeverSatisfied' not in desc
  assert any('JobState='+state in desc for state in ['RUNNING','PENDING','COMPLETING'])
  dependency+=',afterok:18235'
 else:
  # Completed job IDs can age out of scontrol while the pilots run. Verify all
  # finalizer receipts and final epochs instead of attaching an invalid old ID.
  training=e.js(R/'control/basis-seeds-followup-20261010-v1/seed-fresh-20261011/effective-training-submission.json')
  for co_pending in co:
   if not co_pending['training_dependency']:continue
   for model in co_pending['models']:
    if 'training_directory' not in model:continue
    td=Path(model['training_directory']);receipt=e.js(td/'completion.json');assert receipt['done']
    source,epoch=e.resolve(model);record=next(q for q in training if q['name']==model['id']);log=(source.parent/'deepx.log').read_text();assert f"Epoch {record['expected_final_epoch']} |" in log and 'Use-Best-Epoch' in log
  save(C/'training-completion-verified.json',dict(done=True,original_training_job='18235',aged_out=probe.returncode!=0,source='current fresh training plan + completion receipts + final epoch logs'))
 pending=[t for t in tasks if t['mode']=='wide' and t['dependency']=='18235'];save(C/'dependent-wide-tasks.json',pending)
 rec=sbatch(C/'run.sh',['dependent-wide-tasks.json'],dep=dependency,array=f'0-{len(pending)-1}%1',name='ensemble-dependent',hours='02:00:00');records.append(dict(rec,group='dependent',tasks=len(pending),training_dependency='18235'))
 save(C/'full-submission.json',records);print('FULL_SUBMITTED',json.dumps(records),flush=True)
 report=sbatch(C/'report.sh',[],dep='afterany:'+':'.join(r['job_id'] for r in records),name='ensemble-report',hours='00:30:00');save(C/'report-submission.json',report)

if __name__=='__main__':{'pilots':pilots,'full':full}[sys.argv[1]]()
