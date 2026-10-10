from pathlib import Path
import json,subprocess,sys
import numpy as np
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text())
def done(name):
    p=OUT/'jobs'/name/'exit.json'
    ready=p.exists() and json.loads(p.read_text())['returncode']==0
    if ready and not (p.parent/'runtime.json').exists():
        prediction=np.load(p.parent/'raw-predict-00.npz')['value']
        logs=list((p.parent/'outputs').glob('*/deepx.log'))
        assert prediction.dtype==np.complex128
        assert any('Using JAX float type: <class \'jax.numpy.float64\'>' in log.read_text() for log in logs)
        (p.parent/'runtime.json').write_text(json.dumps({'jax_enable_x64':True,'evidence':'completed raw complex128 prediction and logged jax.numpy.float64; post-CLI recording reconstructed because Click exits before trailing script statements','calls':1}))
    return ready
tasks={
    'T1':[j['name'] for j in m['jobs'] if j['task']=='T1'],
    'T2':[j['name'] for j in m['jobs'] if j['task']=='T2']+['A-n1','A-n2','B-n1','B-n2'],
    'T3':['A-n1','A-n2'],
    'T4':[j['name'] for j in m['jobs'] if j['task']=='T4']+['A-n1','A-n2']}
for t,names in tasks.items():
    if not (OUT/(t+'-complete.json')).exists() and all(done(n) for n in names):
        subprocess.run([sys.executable,str(OUT/'analyze.py'),t],check=True)
print({t:sum(done(n) for n in names) for t,names in tasks.items()})
