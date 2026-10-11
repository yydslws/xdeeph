"""Execute after final measured sizes exist. All submission checks are dry run."""
import json,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
base=[sys.executable,'-B',str(B/'submit.py'),'wide','--protocol','se','--material','CrI3','--indices','0','1']
checks=[]
for name,flags in [('stats',[]),('compact',['--storage-mode','compact','--storage-models','CrI3-G96-short-seed42','--storage-structures','10_9']),('audit',['--storage-mode','audit','--storage-models','CrI3-G96-short-seed42','--storage-structures','10_9'])]:
 r=subprocess.run(base+['--record','submission-check-'+name+'.json']+flags,capture_output=True,text=True);assert r.returncode==0,r.stderr;record=json.loads((B/('submission-check-'+name+'.json')).read_text());assert 'job_id' not in record;checks.append(dict(mode=name,estimate_bytes=record['estimate_bytes'],allowed=record['allowed'],submitted=False))
# Whole-experiment gate: twelve explicit structures exceed 20 GiB compact.
# IDs are taken from the same model's real task plan; no all/wildcard shortcuts.
plan=json.loads(Path('/share/lws/projects/xdeeph/results/summaries/se-taylor-wide-v1/tasks.json').read_text());model=plan[0]['model'];entries=[(i,e) for i,e in enumerate(plan) if e['model']==model][:12]
command=[sys.executable,'-B',str(B/'submit.py'),'wide','--protocol','se','--material','CrI3','--indices']+[str(i) for i,e in entries]+['--record','submission-check-overlimit.json','--storage-mode','compact','--storage-models',model,'--storage-structures']+[e['structure_id'] for i,e in entries]
r=subprocess.run(command,capture_output=True,text=True);assert r.returncode!=0,r.stdout
record=json.loads((B/'submission-check-overlimit.json').read_text());assert record['estimate_bytes']>20*2**30 and not record['allowed'] and 'job_id' not in record
command[command.index('submission-check-overlimit.json')]='submission-check-confirmed.json';r=subprocess.run(command+['--confirm-over-20gib'],capture_output=True,text=True);assert r.returncode==0,r.stderr;record2=json.loads((B/'submission-check-confirmed.json').read_text());assert record2['allowed'] and 'job_id' not in record2
(B/'submission-validation.json').write_text(json.dumps(dict(done=True,checks=checks,overlimit_rejected=True,overlimit_bytes=record['estimate_bytes'],explicit_confirmation_accepted=True,no_jobs_submitted=True),indent=2)+'\n')
print('SUBMISSION_GATE_PASS')
