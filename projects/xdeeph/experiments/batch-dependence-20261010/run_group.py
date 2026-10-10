from pathlib import Path
import sys,json,subprocess,os,time
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text());groups=json.loads((OUT/'groups.json').read_text())
for name in groups[sys.argv[1]]:
    if name=='T6':
        for c in m['T6']:
            d=Path(c['directory'])
            if (d/'effective.json').exists() and (d/'exit.json').exists() and json.loads((d/'exit.json').read_text())['returncode']==0:continue
            with (d/'initialization.log').open('w') as f:
                r=subprocess.run([sys.executable,str(OUT/'resume_probe.py'),str(d)],stdout=f,stderr=subprocess.STDOUT)
            (d/'exit.json').write_text(json.dumps({'returncode':r.returncode}))
        continue
    j=next(j for j in m['jobs'] if j['name']==name);d=Path(j['directory'])
    if (d/'exit.json').exists() and json.loads((d/'exit.json').read_text())['returncode']==0:continue
    with (d/'inference.log').open('w') as f:
        r=subprocess.run([sys.executable,str(OUT/'infer.py'),str(d)],stdout=f,stderr=subprocess.STDOUT)
    (d/'exit.json').write_text(json.dumps({'returncode':r.returncode,'finished':time.time()}))
    if r.returncode: raise RuntimeError(name)
