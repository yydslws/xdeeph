import json,csv,hashlib,ast,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent
sizes=json.loads((B/'measured-sizes.json').read_text());rows=[]
for name in ['CrI3','NiBr2','checkpoint-point22']:
 r=json.loads((B/('final-pilot-'+name+'.json')).read_text());assert r['done'] and r['all_equal'] and r['scratch_deleted'];sizes[name]['stats_only_bytes']=r['persistent_bytes'];rows.extend(list(csv.DictReader((B/('final-compare-'+name+'.csv')).open())))
(B/'measured-sizes.json').write_text(json.dumps(sizes,indent=2)+'\n')
with (B/'final-pilot-comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['pilot','file','row','field','equal']);w.writeheader()
 for name in ['CrI3','NiBr2','checkpoint-point22']:
  for row in csv.DictReader((B/('final-compare-'+name+'.csv')).open()):w.writerow(dict(pilot=name,**row))
(B/'final-pilot-complete.json').write_text(json.dumps(dict(done=True,comparisons=len(rows),all_equal=True,persistent_sizes=sizes),indent=2)+'\n')
for p in B.glob('*.py'):ast.parse(p.read_text())
subprocess.run([str(Path('/share/lws/environments/deeph/bin/python')),'-B',str(B/'verify_submission.py')],check=True)
subprocess.run([str(Path('/share/lws/environments/deeph/bin/python')),'-B',str(B/'finalize_v2.py')],check=True)
subprocess.run([str(Path('/share/lws/environments/deeph/bin/python')),'-B',str(B/'space_summary.py')],check=True)
