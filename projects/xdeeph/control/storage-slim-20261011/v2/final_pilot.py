"""Final strict stats-only pilots: only statistic outputs and receipt persist."""
import sys,json,csv,importlib.util,os
from pathlib import Path
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B));os.environ['PYTHONDONTWRITEBYTECODE']='1'
from storage_slim import save,write
name=sys.argv[1]
def module(n):
 spec=importlib.util.spec_from_file_location(n,B/(n+'-slim.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
if name in ['CrI3','NiBr2']:
 w=module('wide');d=w.run('se' if name=='CrI3' else 'basis',name,0,B/'final-pilot'/name)
else:
 c=module('checkpoint-task');d=c.run(22,B/'final-pilot'/name)
old=B.parent/'pilot'/name;comparisons=[]
for p in old.iterdir():
 if p.suffix=='.csv':
  a=list(csv.DictReader(p.open()));b=list(csv.DictReader((d/p.name).open()));assert len(a)==len(b)
  for i,(x,y) in enumerate(zip(a,b)):
   assert x==y,(name,p.name,i)
   for field in x:comparisons.append(dict(file=p.name,row=i,field=field,equal=True))
 elif p.name in ['summary.json','completion.json']:assert json.loads(p.read_text())==json.loads((d/p.name).read_text())
r=json.loads((d/'receipt.json').read_text());assert r['status']=='done' and r['scratch_deleted'] and not Path(r['scratch']).exists()
files=[p for p in d.rglob('*') if p.is_file()]
assert all(p.name=='receipt.json' or p.suffix=='.csv' or p.name in ['summary.json','completion.json','generated-input-manifest.json'] or p.parent.name=='structures' for p in files),[str(p) for p in files]
assert not (d/'compact').exists() and not (d/'audit-raw').exists()
write(B/('final-compare-'+name+'.csv'),comparisons)
save(B/('final-pilot-'+name+'.json'),dict(done=True,comparisons=len(comparisons),all_equal=True,persistent_bytes=sum(p.stat().st_size for p in files),files=[dict(path=str(p),bytes=p.stat().st_size) for p in files],scratch_deleted=True))
print('FINAL_STATS_ONLY_PASS',name,flush=True)
