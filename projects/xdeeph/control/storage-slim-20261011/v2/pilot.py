import os,sys,json,importlib.util,csv
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
B=Path(__file__).resolve().parent;R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(B))
from storage_slim import POLICY,save,write,sha

def module(n):
 s=importlib.util.spec_from_file_location(n,B/(n+'-slim.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=module('wide');c=module('checkpoint-task');rows=[];sizes={}
def compare(old,new,name):
 if old.suffix=='.csv':
  a=list(csv.DictReader(old.open()));b=list(csv.DictReader(new.open()));assert len(a)==len(b)
  for i,(x,y) in enumerate(zip(a,b)):
   assert x.keys()==y.keys()
   for k in x:
    assert x[k]==y[k],(name,i,k,x[k],y[k]);rows.append(dict(pilot=name,file=old.name,row=i,field=k,equal=True))
 else:assert json.loads(old.read_text())==json.loads(new.read_text())
def check_dest(d):
 r=json.loads((d/'receipt.json').read_text());assert r['status']=='done' and r['scratch_deleted'] and not Path(r['scratch']).exists();assert not (d/'compact').exists() and not (d/'audit-raw').exists()
 return sum(p.stat().st_size for p in d.rglob('*') if p.is_file())
for protocol,mat in [('se','CrI3'),('basis','NiBr2')]:
 d=w.run(protocol,mat,0,B/'pilot'/mat);old=B.parent/'pilot'/mat;compare(old/'direction-residuals.csv',d/'direction-residuals.csv',mat);compare(old/'completion.json',d/'completion.json',mat)
 sizes[mat]=dict(stats_only_bytes=check_dest(d),compact_bytes=next((old/'compact').glob('*.npz')).stat().st_size,raw_bytes=sum(p.stat().st_size for p in (old/'audit-raw').rglob('*.h5')))
 save(B/'measured-sizes.json',sizes);print('STATS_ONLY_PASS',mat,sizes[mat],flush=True)
d=c.run(22,B/'pilot/checkpoint-point22');old=B.parent/'pilot/checkpoint-point22'
for name in ['DTR-details.csv','validation-MAE.csv','summary.json']:compare(old/name,d/name,'checkpoint-point22')
sizes['checkpoint-point22']=dict(stats_only_bytes=check_dest(d));save(B/'measured-sizes.json',sizes)
write(B/'pilot-comparison.csv',rows);save(B/'pilot-complete.json',dict(done=True,comparisons=len(rows),all_equal=True,persistent_sizes=sizes));print('STATS_PILOTS_DONE',flush=True)
# One model/one structure only; nonselected compact calls are verified as no-ops.
e,*_=w.resolve('se','CrI3',0);POLICY.update(mode='compact',models=[e['model']],structures=[e['structure_id']])
d=w.run('se','CrI3',0,B/'pilot/compact-CrI3');assert sorted(p.name for p in (d/'compact').glob('*.npz'))==[e['structure_id']+'.npz'];assert not (d/'audit-raw').exists();compare(B.parent/'pilot/CrI3/direction-residuals.csv',d/'direction-residuals.csv','compact-CrI3')
# Reuse previous exact DTR reconstruction; bind ONLY the new compact pilot.
s=(B.parent/'validate_pilot_compact.py').read_text().replace("R=B.parents[1]","R=Path('/share/lws/projects/xdeeph')").replace("['CrI3','NiBr2']","['CrI3']").replace("B/'pilot'/mat","B/'pilot/compact-CrI3'")
exec(compile(s,str(B/'validate_pilot_compact.py'),'exec'),{'__file__':str(B/'validate_pilot_compact.py'),'__name__':'__main__'})
print('COMPACT_PASS',flush=True)
