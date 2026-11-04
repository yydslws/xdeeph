from pathlib import Path
import json,re,time,subprocess
E=Path(__file__).resolve().parents[1];C=E/'control';jobs=json.loads((C/'active-training-jobs.json').read_text());gates={}
while True:
 live=subprocess.check_output(['squeue','-h','-j',','.join(j['job_id'] for j in jobs),'-o','%i'],text=True).split()
 for j in jobs:
  key=str(j['multiplier']);d=E/'training'/f'lr{key}'
  for out in (d/'outputs-cached').glob('*'):
   log=out/'deepx.log'
   if not log.exists():continue
   s=log.read_text();matches=re.findall(r'\[train\] Epoch (\d+) .*?Val-Loss ([\deE.+-]+)',s)
   if matches and key not in gates:
    ep,val=matches[0];v=float(val);ok=2.916450e-6<=v<=2.916450e-4 and 'applying new optimizer' in s and 'loading the `latest` model' in s
    gates[key]=dict(multiplier=j['multiplier'],passed=ok,first_logged_epoch=int(ep),first_val_loss=v,reference_val_loss=2.916450e-5,random_epoch1_val_loss=.2047593,output=str(out));(C/'live-loading-gates.json').write_text(json.dumps(gates,indent=2)+'\n');print('LOADING GATE',key,gates[key],flush=True)
    if not ok:
     owned=[x['job_id'] for x in jobs if x['job_id'] in live]
     if owned:subprocess.run(['scancel',*owned],check=True)
     (C/'status.json').write_text(json.dumps(dict(status='stopped_loading_gate_failed',gates=gates,cancelled_task_jobs=owned),indent=2)+'\n');raise SystemExit(2)
 if not live:break
 time.sleep(5)
print('Training jobs ended; gate records:',gates,flush=True)
