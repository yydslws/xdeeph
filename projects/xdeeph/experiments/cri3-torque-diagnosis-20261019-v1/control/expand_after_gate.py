import os,json,time,subprocess,hashlib,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';O=E.parent/'tangential-response-matrix-20261018-v1/control'
def save(q,v):q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
while not (C/'pilot-gate.json').exists():
 status=subprocess.check_output(['squeue','-h','-j','30115','-o','%i'],text=True).strip()
 if not status:raise RuntimeError('Pilot stopped before reproduction gate')
 time.sleep(20)
gate=json.loads((C/'pilot-gate.json').read_text());assert gate['passed'];assert max(gate['max_difference_meV'].values())<1e-10
assert sum(q.stat().st_size for q in E.rglob('*') if q.is_file())<5*2**30
# Inspect only this task's own node-local raw footprint, without modifying its job.
checkpoint=subprocess.check_output(['srun','--jobid=30115','--overlap','-n','1','-c','1','--cpu-bind=none','du','-sb','/tmp/storage-slim-30115-h9u571wx'],text=True).strip();scratch=int(checkpoint.split()[0]);assert scratch<1024*2**20
save(C/'pilot-expansion-resource-checkpoint.json',dict(reproduction_passed=True,pilot_structure='16_9',model='CrI3-G160-long-seed42',scratch_bytes=scratch,share_bytes=sum(q.stat().st_size for q in E.rglob('*') if q.is_file()),remaining_pilot_diagnosis_running=True,original_pilot_job_unchanged=True))
ms=json.loads((O/'models.json').read_text());ms=[m for m in ms if m['material']=='CrI3' or m['id']=='NiBr2-G96-long'];jobs=[]
for mi,m in enumerate(ms):
 for si in range(4):
  if (mi,si)==(3,0):continue
  cmd=['sbatch','--parsable','--job-name=torque-diag-expanded-'+str(mi)+'-'+str(si),'--cpus-per-task=128','--mem=96G','--time=720','--exclude=qdd10nb24a01g1','--output='+str(E/'logs/expanded-%j.out'),'--error='+str(E/'logs/expanded-%j.err'),str(C/'task.sbatch'),str(mi),str(si),'full']
  jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(dict(job_id=jid,modelindex=mi,structureindex=si));save(C/'expanded-full-submission.json',jobs)
save(C/'expanded-dispatch-finish.json',dict(done=True,pilot_gate=gate,jobs=jobs,final_aggregation_owner='original coordinator 30118'))
print('Dispatched 19 independent full structures after pilot numerical gate',flush=True)
