from response_core import *
import subprocess,time,shutil

def root_for(phase,mid,sid):
 root=E/phase/mid/sid;mapping=root/'recovery.json'
 return Path(json.loads(mapping.read_text())['result_root']) if mapping.exists() else root

def recover_if_needed():
 manifest=C/'saved-kcheck-recovery-submission.json'
 if manifest.exists():
  ids=[r['job_id'] for r in json.loads(manifest.read_text())['jobs']]
  while ids and subprocess.run(['squeue','--noheader','--jobs='+','.join(ids),'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(30)
 finalize_saved([E/'pilot'/MS[mi]['id']/SEL[MS[mi]['material']]['selected'][si]['id'] for mi in [0,8] for si in [0,1]])
 jobs=[];mapping=[]
 for mi in [0,8]:
  for si in [0,1]:
   m=MS[mi];sid=SEL[m['material']]['selected'][si]['id'];root=E/'pilot'/m['id']/sid
   if (root/'completion.json').exists():continue
   if (root/'k-check.json').exists():continue
   # Only retry an interrupted computational stage with a passed zero check;
   # scientific zero/k gate failures are never retried or relaxed.
   if not (root/'zero-check.json').exists() or not json.loads((root/'zero-check.json').read_text())['passed']:continue
   dest=E/'pilot-recovery'/m['id']/sid
   if dest.exists():raise RuntimeError('Recovery already attempted; inspect retained diagnostics')
   cmd=['sbatch','--parsable','--job-name=fvf-recover-'+str(mi)+'-'+str(si),'--cpus-per-task=8','--mem=32G','--time=360','--exclude=qdd10nb24a01g1','--output='+str(E/f'logs/recover-{mi}-{si}-%j.out'),'--error='+str(E/f'logs/recover-{mi}-{si}-%j.err'),str(C/'task.sbatch'),str(mi),str(si),'pilot-recovery'];jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(jid);mapping.append(dict(job_id=jid,original_root=str(root),result_root=str(dest)))
 if not jobs:return
 save(C/'pilot-recovery-submission.json',dict(jobs=mapping,settings_unchanged=True,density_contraction_equivalence_checked=True))
 while subprocess.run(['squeue','--noheader','--jobs='+','.join(jobs),'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(60)
 for row in mapping:
  old,new=Path(row['original_root']),Path(row['result_root']);assert json.loads((new/'completion.json').read_text())['done'];save(old/'recovery.json',row)
  # Original interrupted task created this local scratch. Its raw outputs are
  # superseded only after complete replacement statistics and SHA checks.
  receipt=json.loads((old/'run/receipt.json').read_text());scratch=Path(receipt['scratch']);node=receipt['hostname'];save(old/'superseded-scratch.json',dict(path=str(scratch),node=node,receipt=str(old/'run/receipt.json'),replacement_statistics=str(new/'statistics.json'),action='retained pending final verified cleanup; no other task data touched'))

  cmd=['sbatch','--parsable','--job-name=fvf-clean-recovered','--nodelist='+node,'--cpus-per-task=1','--mem=2G','--time=20','--output='+str(E/'logs/cleanup-%j.out'),'--error='+str(E/'logs/cleanup-%j.err'),'--wrap','/share/lws/environments/deeph/bin/python -B '+str(C/'cleanup_superseded.py')+' '+str(old)+' '+str(new)];jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
  while subprocess.run(['squeue','--noheader','--jobs='+jid,'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(30)
  assert json.loads((old/'superseded-cleanup.json').read_text())['done']


def correct_pilot_globals():
 manifest=C/'global-correction-submission.json'
 if manifest.exists():
  existing=[r['job_id'] for r in json.loads(manifest.read_text())['jobs']]
  while subprocess.run(['squeue','--noheader','--jobs='+','.join(existing),'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(60)
 finalize_saved([E/'pilot-global'/MS[mi]['id']/SEL[MS[mi]['material']]['selected'][si]['id'] for mi in [0,8] for si in [0,1]])
 jobs=[];records=[]
 for mi in [0,8]:
  for si in [0,1]:
   m=MS[mi];sid=SEL[m['material']]['selected'][si]['id'];root=root_for('pilot',m['id'],sid)
   if (root/'statistics.json').exists() and json.loads((root/'statistics.json').read_text())['meta'].get('global_full_rotates_ligand_moments'):continue
   target=E/'pilot-global'/m['id']/sid
   if (target/'completion.json').exists():continue
   cmd=['sbatch','--parsable','--job-name=fvf-global-'+str(mi)+'-'+str(si),'--cpus-per-task=8','--mem=32G','--time=120','--exclude=qdd10nb24a01g1','--output='+str(E/f'logs/global-{mi}-{si}-%j.out'),'--error='+str(E/f'logs/global-{mi}-{si}-%j.err'),str(C/'task.sbatch'),str(mi),str(si),'pilot-global'];jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(jid);records.append(dict(job_id=jid,modelindex=mi,structureindex=si))
 if jobs:
  save(C/'global-correction-submission.json',dict(jobs=records,reason='Br/I nonzero input magnetic moments must rotate in the full global check; local/frozen definition unchanged'))
  while subprocess.run(['squeue','--noheader','--jobs='+','.join(jobs),'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(60)

def finalize_saved(roots):
 jobs=[]
 for root in roots:
  if (root/'completion.json').exists():continue
  if not (root/'statistics.json').exists() or not (root/'k-check.json').exists():continue
  receipt=json.loads((root/'run/receipt.json').read_text())
  if not (receipt.get('reason')=="AssertionError('No statistical result: refuse cleanup')" or ('source modified' in receipt.get('reason','') and str(C/'predeclared.md') in receipt.get('reason',''))):continue
  cmd=['sbatch','--parsable','--job-name=fvf-finalize-saved','--nodelist='+receipt['hostname'],'--cpus-per-task=1','--mem=2G','--time=30','--output='+str(E/'logs/finalize-saved-%j.out'),'--error='+str(E/'logs/finalize-saved-%j.err'),'--wrap','/share/lws/environments/deeph/bin/python -B '+str(C/'finalize_saved_task.py')+' '+str(root)];jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(jid)
 if jobs:
  save(C/('finalize-saved-submission-'+jobs[0]+'.json'),dict(jobs=jobs,roots=list(map(str,roots)),numerical_results_recomputed=False))
  while subprocess.run(['squeue','--noheader','--jobs='+','.join(jobs),'--format=%i'],stdout=subprocess.PIPE,text=True).stdout.strip():time.sleep(30)
