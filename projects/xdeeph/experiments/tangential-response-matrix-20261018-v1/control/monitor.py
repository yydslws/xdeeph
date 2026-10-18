import json,time,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[1];last=set()
while True:
 files=set(E.glob('pilot/*/*/*/result*.json'))|set(E.glob('pilot/*/*/*/k-check.json'))|set(E.glob('full/*/*/completion.json'))
 for p in sorted(files-last):
  v=json.loads(p.read_text());print('NEW',str(p.relative_to(E)),json.dumps({k:v.get(k) for k in ['passed','k','elapsed_seconds','change','done'] if k in v}),flush=True)
 last=files
 error=E/'control/orchestration-error.json'
 if error.exists():print('ERROR',error.read_text(),flush=True);break
 if (E/'completion.json').exists() and json.loads((E/'completion.json').read_text()).get('done'):print('COMPLETE',flush=True);break
 phase='full' if (E/'control/full-submission.json').exists() else 'pilot';submission=E/'control'/(phase+'-submission.json');jobs=json.loads(submission.read_text())
 ids=','.join(j['job_id'] for j in jobs);status=subprocess.check_output(['squeue','-h','-j',ids,'-o','%i %T %M'],text=True).strip();print('STATUS',phase,status.replace('\n','; '),flush=True)
 time.sleep(55)
