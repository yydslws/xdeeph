"""Wait for actual inference completion, then analyze; never change Slurm jobs."""
from pathlib import Path
import os,json,subprocess,time,sys
OUT=Path(__file__).resolve().parent;PY='/share/lws/environments/deeph-xlafix/bin/python'
os.environ['PYTHONPYCACHEPREFIX']=str(OUT/'pycache')
def run(script,*args):
 with (OUT/(script.removesuffix('.py')+'-execution.log')).open('a') as f:
  subprocess.run([PY,str(OUT/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
m=json.loads((OUT/'manifest.json').read_text())
while True:
 cal=[Path(j['directory'])/'runtime.json' for j in m['jobs'] if j['calibration']]
 if all(p.exists() for p in cal):break
 time.sleep(20)
assert all(json.loads(p.read_text())['success'] for p in cal),'Calibration inference failed'
run('analyze.py','--calibration')
assert json.loads((OUT/'calibration.json').read_text())['passed']
run('submit_targets.py')
print('CALIBRATION_PASSED_TARGETS_SUBMITTED',flush=True)
while True:
 jobs=[Path(j['directory'])/'runtime.json' for j in m['jobs']]
 states=[json.loads(p.read_text()).get('success') if p.exists() else None for p in jobs]
 (OUT/'monitor-counts.json').write_text(json.dumps({'done':states.count(True),'failed':states.count(False),'waiting_or_running':states.count(None),'total':len(jobs)},indent=2)+'\n')
 if all(p.exists() for p in jobs):break
 time.sleep(30)
run('analyze.py')
run('verify_protected.py')
run('report.py')
print('ALL_ANALYZED',flush=True)
