import json,csv,hashlib,subprocess,ast
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path('/share/lws/projects/xdeeph')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8*2**20),b''):h.update(x)
 return h.hexdigest()
sizes=json.loads((B/'measured-sizes.json').read_text());rows=[]
for mat,models in [('CrI3',16),('NiBr2',36)]:
 n=models*20;v=n*sizes[mat]['stats_only_bytes'];rows.append(dict(material=mat,models=models,structures_per_model=20,tasks=n,measured_bytes_per_task=sizes[mat]['stats_only_bytes'],persistent_bytes=v,MiB=v/2**20,GiB=v/2**30))
(B/'persistent-estimate.json').write_text(json.dumps(dict(rows=rows,total_bytes=sum(r['persistent_bytes'] for r in rows),basis='successful measured entire pilot task directories; no compact/audit; model/task varying receipt lengths and graph sizes can change estimate',excludes='failed raw copies, scheduler logs, source inputs and checkpoints already present'),indent=2)+'\n')
with (B/'persistent-estimate.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p=B/'preservation-check.json';r=json.loads(p.read_text());r.update(status='end',after={p:sha(p) for p in r['before']});r['all_unchanged']=r['before']==r['after'];assert r['all_unchanged'];p.write_text(json.dumps(r,indent=2)+'\n')
for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
for p in [B/'storage_slim.py',*B.glob('*-slim.py'),B/'checkpoint-point-slim.sh']:
 old=B.parent/p.name
 diff=subprocess.run(['diff','-u','--label','before/'+p.name,'--label','v2/'+p.name,str(old),str(p)],stdout=subprocess.PIPE,text=True).stdout
 (B/'diffs'/(p.name+'.patch')).write_text(diff)
for name in ['submit.py','run_submission.py']:
 diff=subprocess.run(['diff','-u','--label','/dev/null','--label','v2/'+name,'/dev/null',str(B/name)],stdout=subprocess.PIPE,text=True).stdout
 (B/'diffs'/(name+'.patch')).write_text(diff)
subprocess.run(['df','-h','/share'],stdout=(B/'df-end.txt').open('w'),check=True)
subprocess.run(['df','-B1','/share'],stdout=(B/'space/df-end-bytes.txt').open('w'),check=True)
print(json.dumps(rows,indent=2));print('PRESERVATION',r['all_unchanged'])
