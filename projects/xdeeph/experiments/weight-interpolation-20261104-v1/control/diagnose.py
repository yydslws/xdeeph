"""One Slurm allocation; endpoints only. Conditional revision3 continuation."""
import os,sys,json,subprocess,time,concurrent.futures
from pathlib import Path
C=Path(__file__).resolve().parent;E=C.parent
PY='/share/lws/environments/deeph/bin/python';RUNTIME='/share/lws/environments/deeph-xlafix/bin/python'
def run(name,args):
 with (E/'logs'/f'{name}-{os.environ["SLURM_JOB_ID"]}.log').open('x') as f:
  result=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 return dict(name=name,returncode=result.returncode)
def main():
 assert os.environ.get('SLURM_JOB_ID')
 api=run('diag-loss-api',[RUNTIME,'-B',str(C/'loss_api.py')]);print('LOSS_API',api,flush=True)
 probe=run('diag-aggregation',[RUNTIME,'-B',str(C/'probe_aggregation.py')]);print('AGGREGATION',probe,flush=True)
 tasks=[(f'diag-original-{i}-{chunk}',[PY,'-B',str(C/'diagnose_original.py'),str(i),str(chunk)]) for i in range(4) for chunk in [6,7]]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(lambda t:run(*t),tasks))
 (C/'diagnosis-original-jobs.json').write_text(json.dumps(results,indent=2)+'\n');print('ORIGINAL_DONE',results,flush=True)
 # Subsequent endpoint-only native-loss probes share this same allocation.
 subprocess.run([PY,'-B',str(C/'diagnosis_finish.py')],check=True)
if __name__=='__main__':main()
