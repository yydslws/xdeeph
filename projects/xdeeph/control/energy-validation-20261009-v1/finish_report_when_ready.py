import sys,time,json,subprocess
from pathlib import Path
C=Path('/share/lws/projects/xdeeph/control/energy-validation-20261009-v1');p=json.loads((C/'energy-plan.json').read_text());root=Path(p['root']);previous=-1
for _ in range(80):
 count=sum((root/'circle'/m['run_id']/'summary.json').exists() for m in p['models'])
 if count!=previous:print('completed curve spectra',count,'/12',flush=True);previous=count
 if count==12:break
 time.sleep(10)
else:raise RuntimeError('Curves not complete; inspect Slurm jobs, no false completion')
subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'check_platform.py')],check=True,stdout=subprocess.DEVNULL)
with (C/'build-report.log').open('w') as log:
 subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'build_report.py')],check=True,stdout=log,stderr=subprocess.STDOUT)
print('REPORT COMPLETE',root/'summary/results.md',flush=True)
