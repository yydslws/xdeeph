"""Submit inference only after both real calibration jobs have passed."""
import json,subprocess,os
from pathlib import Path
OUT=Path(__file__).resolve().parent
cal=json.loads((OUT/'calibration.json').read_text());assert cal['passed']
assert not (OUT/'submission-targets.json').exists()
m=json.loads((OUT/'manifest.json').read_text());submitted=[]
for j in m['jobs']:
 if j['calibration']:continue
 d=Path(j['directory'])
 env={k:v for k,v in os.environ.items() if not k.startswith('SBATCH_')}
 # Existing batch-forward reference node and explicit new-directory log destinations.
 args=['sbatch','--parsable','--nodelist=qdd10nb24a04g1',f'--output={d}/slurm-%j.out',f'--error={d}/slurm-%j.err',str(d/'submit.sh')]
 r=subprocess.run(args,env=env,capture_output=True,text=True,check=True)
 submitted.append({'name':j['name'],'job_id':r.stdout.strip()});(OUT/'submission-targets.json').write_text(json.dumps(submitted,indent=2)+'\n');print(submitted[-1],flush=True)
