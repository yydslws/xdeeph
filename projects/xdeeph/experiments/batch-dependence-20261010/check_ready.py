from pathlib import Path
import json,subprocess,sys
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text())
def done(name):
    p=OUT/'jobs'/name/'exit.json'
    return p.exists() and json.loads(p.read_text())['returncode']==0
tasks={
    'T1':[j['name'] for j in m['jobs'] if j['task']=='T1'],
    'T2':[j['name'] for j in m['jobs'] if j['task']=='T2']+['A-n1','A-n2','B-n1','B-n2'],
    'T3':['A-n1','A-n2'],
    'T4':[j['name'] for j in m['jobs'] if j['task']=='T4']+['A-n1','A-n2']}
for t,names in tasks.items():
    if not (OUT/(t+'-complete.json')).exists() and all(done(n) for n in names):
        subprocess.run([sys.executable,str(OUT/'analyze.py'),t],check=True)
print({t:sum(done(n) for n in names) for t,names in tasks.items()})
