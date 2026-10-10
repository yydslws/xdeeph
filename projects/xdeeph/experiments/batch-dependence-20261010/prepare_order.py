from pathlib import Path
import json,tomllib,tomli_w,subprocess
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text())
name='B-pair-32-ordered';d=OUT/'jobs'/name;d.mkdir(parents=True,exist_ok=True)
cfg=tomllib.loads((OUT/'jobs/B-pair-32/config.toml').read_text());cfg['data']['outputs_dir']=str(d/'outputs');(d/'config.toml').write_text(tomli_w.dumps(cfg))
j=dict(next(j for j in m['jobs'] if j['name']=='B-pair-32'));j.update(name=name,directory=str(d));m['jobs'].append(j);(OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
groups=json.loads((OUT/'groups.json').read_text());groups['T2-order']=[name];(OUT/'groups.json').write_text(json.dumps(groups,indent=2)+'\n')
script=OUT/'submit-T2-order.sh';text=(OUT/'submit-T2.sh').read_text().replace('bd-T2','bd-T2-order').replace('/tmp/T2','/tmp/T2-order').replace('run_group.py T2','run_group.py T2-order');script.write_text(text)
r=subprocess.run(['sbatch','--parsable',f'--output={OUT}/T2-order-%j.out',f'--error={OUT}/T2-order-%j.err',str(script)],capture_output=True,text=True,check=True);(d/'submission.json').write_text(json.dumps({'job_id':r.stdout.strip()}));print(r.stdout.strip())
