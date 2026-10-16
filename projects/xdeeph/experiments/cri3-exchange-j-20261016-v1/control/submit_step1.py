import json,math,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1]
groups=json.loads((C/'groups.json').read_text());pilot=next(iter(groups));r=json.loads((E/'tasks'/('overlap-'+pilot)/'receipt.json').read_text());assert r['passed']
remaining=[g for g in groups if g!=pilot];(C/'step1-groups.json').write_text(json.dumps(remaining))
res=dict(cpus=12,memory_MiB=math.ceil(r['peak_RSS_bytes']*1.5/2**20),time_minutes=max(1,math.ceil(r['elapsed_seconds']*1.5/60)),scratch_reserve_bytes=math.ceil(r['peak_scratch_bytes']*1.5),scale=1.5,pilot_job='23416')
(C/'step1-resources.json').write_text(json.dumps(res,indent=2))
s=(C/'step1-pilot.sbatch').read_text().replace('cri3-J-S-pilot','cri3-J-S').replace('--cpus-per-task=8',f'--cpus-per-task={res["cpus"]}').replace('--mem=32G',f'--mem={res["memory_MiB"]}M').replace('--time=04:00:00',f'--time=00:{res["time_minutes"]:02}:00')
s=s[:s.index('/usr/bin/time -v')]+f'/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B {C}/step1.py array\n'
p=C/'step1-array.sbatch';p.write_text(s);job=subprocess.check_output(['sbatch','--parsable',f'--array=0-{len(remaining)-1}',str(p)],text=True).strip();(C/'step1-submission.json').write_text(json.dumps(dict(job_id=job,groups=remaining,resources=res),indent=2));print(job)
