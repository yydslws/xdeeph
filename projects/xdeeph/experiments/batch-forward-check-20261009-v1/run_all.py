from pathlib import Path
import sys,json,subprocess,os
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text())
selected=[j for j in m['jobs'] if (j['run_id']=='batch-4' if sys.argv[1]=='historical' else j['run_id']!='batch-4' and j['precision']=='fp64')]
selected.sort(key=lambda j:(j['precision'],-j['batch_size']))
for j in selected:
    directory=Path(j['directory'])
    assert not list((directory/'outputs').glob('*/dft/*/hamiltonian_pred.h5'))
    env=os.environ.copy();env['JAX_ENABLE_X64']='1' if j['precision']=='fp64' else '0'
    print('START',j['name'],flush=True)
    with (directory/'inference.log').open('w') as log:
        subprocess.run(['/share/lws/environments/deeph-xlafix/bin/python',str(OUT/'infer.py'),str(directory)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('DONE',j['name'],flush=True)
