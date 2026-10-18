import json,subprocess,sys,time,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
ms=json.loads((C/'models.json').read_text());sel=json.loads((C/'selection.json').read_text())
jobs=[]
for mi,m in enumerate(ms):
 for si,s in enumerate(sel[m['material']]['selected']):
  phase='pilot' if mi in [0,8] and si==0 else 'full';r=E/phase/m['id']/s['id']
  if (r/'completion.json').exists():continue
  cmd=['sbatch','--parsable',f'--job-name=tangent-resume-{mi}-{si}','--cpus-per-task=8','--mem=16G','--time=1440','--exclude=qdd10nb24a01g1','--output='+str(E/'logs/resume-%j.out'),'--error='+str(E/'logs/resume-%j.err'),str(C/'resume-task.sbatch'),str(mi),str(si),phase]
  jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(dict(job_id=jid,modelindex=mi,structureindex=si,phase=phase));(C/'recovery-submission.json').write_text(json.dumps(jobs,indent=2)+'\n');print(jid,mi,si,phase,flush=True)
assert len(jobs)==13
v=json.loads((E/'completion.json').read_text());v.update(status='recovery_running',done=False,completed_pairs=27,recovery_jobs=jobs,failure_reason='13 jobs reached original 6-hour Slurm time limit; only missing H responses resumed with 24-hour limit');(E/'completion.json').write_text(json.dumps(v,indent=2)+'\n')
dep='afterany:'+':'.join(j['job_id'] for j in jobs)
cmd=['sbatch','--parsable','--job-name=tangent-recover-finish','--cpus-per-task=1','--mem=2G','--time=1440','--dependency='+dep,'--output='+str(E/'logs/recover-finish-%j.out'),'--error='+str(E/'logs/recover-finish-%j.err'),str(C/'recovery-finish.sbatch')]
jid=subprocess.check_output(cmd,text=True).strip();(C/'recovery-finish-submission.json').write_text(json.dumps(dict(job_id=jid,dependency=dep),indent=2)+'\n');print('finish',jid)
