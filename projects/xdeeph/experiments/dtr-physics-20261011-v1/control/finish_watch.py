import time,os,subprocess,hashlib,json
from pathlib import Path
D=Path('/share/lws/projects/xdeeph/experiments/dtr-physics-20261011-v1');pid=856236
while Path(f'/proc/{pid}/stat').exists():
 try:
  if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(5)
# The original implementation may write the same report after the optimized one.
# Reapply the interpretation only when its generated report is present and lacks it.
p=D/'results.md'
if p.exists() and not p.read_text().startswith('目前没有证据'):
 subprocess.run(['/share/lws/environments/deeph/bin/python','-B',str(D/'control/finalize.py')],check=True)
r=json.loads((D/'control/execution.json').read_text());r['status']='complete';r['optimized_implementation']=str(D/'control/fast_finish.py');(D/'control/execution.json').write_text(json.dumps(r,indent=2)+'\n')
