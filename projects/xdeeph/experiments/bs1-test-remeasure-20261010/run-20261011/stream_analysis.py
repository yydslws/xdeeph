from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,time,os
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text());futures={}
os.environ.update(PYTHONPYCACHEPREFIX=str(OUT/'pycache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def analyze(j):
 d=Path(j['directory'])
 with (d/'analysis.log').open('w') as f:
  r=subprocess.run(['/share/lws/environments/deeph-xlafix/bin/python',str(OUT/'analyze_one.py'),j['name']],stdout=f,stderr=subprocess.STDOUT)
 return {'name':j['name'],'exit_code':r.returncode}
with ThreadPoolExecutor(max_workers=4) as pool:
 while True:
  for j in m['jobs']:
   d=Path(j['directory']);rp=d/'runtime.json'
   if j['name'] in futures:continue
   if (d/'mae-confirmed.json').exists():futures[j['name']]=None;continue
   if rp.exists():
    rt=json.loads(rp.read_text())
    futures[j['name']]=pool.submit(analyze,j) if rt['success'] else None
  if len(futures)==len(m['jobs']):break
  time.sleep(20)
 results=[f.result() for f in futures.values() if f is not None]
(OUT/'stream-analysis-complete.json').write_text(json.dumps(results,indent=2)+'\n');print(results,flush=True)
