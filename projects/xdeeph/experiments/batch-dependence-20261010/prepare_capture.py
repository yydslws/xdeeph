from pathlib import Path
import tomllib,tomli_w,subprocess,json
OUT=Path(__file__).resolve().parent
for n in [1,2]:
    d=OUT/'T5'/f'n{n}';d.mkdir(parents=True,exist_ok=True)
    cfg=tomllib.loads((OUT/'jobs'/f'A-n{n}'/'config.toml').read_text());cfg['data']['outputs_dir']=str(d/'outputs')
    (d/'config.toml').write_text(tomli_w.dumps(cfg))
    source=(OUT/'submit-T1-n1.sh').read_text()
    source=source.replace('bd-T1-n1',f'bd-T5-n{n}').replace('/tmp/T1-n1',f'/tmp/T5-n{n}')
    source=source.replace(f'{OUT}/run_group.py T1-n1',f'{OUT}/capture.py {d}')
    script=OUT/f'submit-T5-n{n}.sh';script.write_text(source)
    r=subprocess.run(['sbatch','--parsable',f'--output={OUT}/T5-n{n}-%j.out',f'--error={OUT}/T5-n{n}-%j.err',str(script)],capture_output=True,text=True,check=True)
    (d/'submission.json').write_text(json.dumps({'job_id':r.stdout.strip()}));print(n,r.stdout.strip())
