"""Wait for this evaluation only; aggregate after every task is scored."""
import json,subprocess,time
from pathlib import Path
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/se-taylor-wide-v1';OUT=ROOT/'results/summaries/se-taylor-wide-v1'
jobs=json.loads((OUT/'tasks.json').read_text());last=None
while True:
    complete=sum((Path(j['directory'])/'completion.json').exists() for j in jobs)
    started=sum((Path(j['directory'])/'runtime.json').exists() for j in jobs)
    state=(complete,started)
    if state!=last:print(time.strftime('%H:%M:%S'),'scored',complete,'started',started,'of',len(jobs),flush=True);last=state
    if complete==len(jobs):break
    time.sleep(15)
subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'run.py'),'aggregate'],cwd=ROOT,check=True)
subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'report.py')],cwd=ROOT,check=True)
