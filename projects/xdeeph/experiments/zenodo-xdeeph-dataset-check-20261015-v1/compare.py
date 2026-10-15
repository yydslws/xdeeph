from pathlib import Path
import json,time,runpy,h5py
O=Path(__file__).resolve().parent
samples={}
for material in ['CrI3','NiBr2']:
 p=next((O/'sample'/material).iterdir()); r={'texts':{},'h5':{}}
 for f in p.iterdir():
  if f.suffix!='.h5':r['texts'][f.name]=f.read_text()
  else:
   with h5py.File(f,'r') as h:
    keys=list(h); r['h5'][f.name]={'keys_count':len(keys),'keys_sample':keys[:10],'attrs':dict(h.attrs),'shapes':{str(shape):sum(1 for k in keys if h[k].shape==shape) for shape in set(h[k].shape for k in keys)},'datasets_sample':{k:{'shape':h[k].shape,'dtype':str(h[k].dtype),'values_real':h[k][()].ravel()[:8].real.tolist(),'values_imag':h[k][()].ravel()[:8].imag.tolist()} for k in keys[:3]}}
 samples[material]=r
(O/'sample-inspection.json').write_text(json.dumps(samples,indent=2,default=str));print('sample inspection ready',flush=True)
t=time.time()
while not (O/'analysis-ready').exists():
 if time.time()-t>6000:raise TimeoutError('Analysis script not ready')
 time.sleep(5)
runpy.run_path(str(O/'analyze.py'),run_name='__main__')
