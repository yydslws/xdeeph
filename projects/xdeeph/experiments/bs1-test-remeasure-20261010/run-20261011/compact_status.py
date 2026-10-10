from pathlib import Path
from collections import Counter
import json,subprocess
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text());submitted=json.loads((OUT/'submission-targets.json').read_text());submitted=list({x['name']:x for x in submitted+(json.loads((OUT/'submission-retries.json').read_text()) if (OUT/'submission-retries.json').exists() else [])}.values());ids=','.join(x['job_id'] for x in submitted)
r=subprocess.run(['squeue','-h','-j',ids,'-o','%i|%T|%N|%R'],capture_output=True,text=True);lines=[x.split('|') for x in r.stdout.splitlines() if '|' in x];print('queue_states',dict(Counter(x[1] for x in lines)));print('nodes',dict(Counter(x[2] for x in lines if x[1]=='RUNNING')))
states=Counter();started=[];fail=[]
for j in m['jobs']:
 d=Path(j['directory']);rp=d/'runtime.json';bp=d/'actual-batches.json'
 if rp.exists():
  v=json.loads(rp.read_text());states['done' if v['success'] else 'failed']+=1
  if not v['success']:fail.append({'job':j['name'],'log_tail':(d/'inference.log').read_text().splitlines()[-1]})
 elif bp.exists():
  states['forward_started']+=1
  try:b=json.loads(bp.read_text())
  except json.JSONDecodeError:continue
  started.append({'name':j['name'],'batches':len(b),'expected':len(j['expected_batches']),'actual_bs':sorted({x['actual_structure_count'] for x in b})})
 else:states['not_at_forward']+=1
print('inference_states',dict(states));print('forward_progress',json.dumps(started));print('failures',json.dumps(fail,ensure_ascii=False));(OUT/'latest-status.json').write_text(json.dumps({'queue':lines,'states':dict(states),'started':started,'failures':fail},ensure_ascii=False,indent=2)+'\n')
