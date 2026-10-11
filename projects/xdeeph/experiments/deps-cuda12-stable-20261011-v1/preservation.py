from pathlib import Path
import hashlib,json,sys,time
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
 return h.hexdigest()
if sys.argv[1]=='start':
 paths={R/'HANDOFF.md',R/'AGENTS.md'}
 for name in ['batch-dependence-20261010','bs1-test-remeasure-20261010']:
  d=R/'experiments'/name
  paths.update(p for p in d.glob('*') if p.is_file() and p.suffix in {'.json','.csv','.md','.py','.sh'})
  paths.update(p for p in (d/'inputs').rglob('*.npz'))
 for run,mat in [('capacity-scan-gaussian-n160-long','CrI3'),('capacity-scan-gaussian-n96','CrI3'),('capacity-scan-gaussian-n96-long','NiBr2'),('capacity-scan-bessel-n20-long','NiBr2'),('batch-4','CrI3'),('wide-batch-4','CrI3'),('wide-batch-4-long','CrI3')]:
  d=R/'checkpoints'/mat/run/'model'
  paths.update(p for p in d.rglob('*') if p.is_file())
 paths.update(p for p in (R/'experiments/batch-dependence-20261010/T8/2x1x1').rglob('*') if p.is_file() and (p.suffix in {'.npy','.npz','.toml'}))
 d={'start_time':time.time(),'before':{str(p):sha(p) for p in sorted(paths)}}
else:
 d=json.loads((B/'preservation-check.json').read_text());d['after']={p:sha(Path(p)) for p in d['before']};d['changed']=[p for p,h in d['before'].items() if d['after'][p]!=h];d['unchanged']=not d['changed'];d['end_time']=time.time()
(B/'preservation-check.json').write_text(json.dumps(d,indent=2)+'\n')
print(len(d['before']),d.get('unchanged'))
