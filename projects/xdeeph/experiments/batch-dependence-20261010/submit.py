from pathlib import Path
import subprocess,json
OUT=Path(__file__).resolve().parent
result={'T1-n1':'17429'}
for group in json.loads((OUT/'groups.json').read_text()):
    if group=='T1-n1':continue
    r=subprocess.run(['sbatch','--parsable',str(OUT/f'submit-{group}.sh')],capture_output=True,text=True,check=True)
    result[group]=r.stdout.strip().split(';')[0]
    (OUT/'submission.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
