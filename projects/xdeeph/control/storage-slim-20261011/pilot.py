import os,sys,json,importlib.util,csv
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE']='1'
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path.insert(0,str(B))
from storage_slim import sha,save,protect,write

def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
wide=module('slim_wide',B/'wide-slim.py');check=module('slim_check',B/'checkpoint-task-slim.py')
files=[R/'HANDOFF.md',R/'control/checkpoint-learning-20261010-v1/plan.json']
for protocol,mat in [('se','CrI3'),('basis','NiBr2')]:
 e,source,ep,mode,out=wide.resolve(protocol,mat,0)
 files.extend([Path(e['manifest']),Path(e['directory'])/'config.toml',Path(e['directory'])/'direction-residuals.csv',source/'train.toml',source/'variables.json'])
 files.extend(f for k in ['params','states'] for f in (source/k/f'{mode}.pytree'/f'epoch_{ep}').rglob('*') if f.is_file())
 info=wide.read(e['manifest']);files.append(Path(info['graph']) if Path(info['graph']).exists() else Path(info['source_graph']))
p=check.old.read(check.old.C/'plan.json')['points'][22];files.extend([Path(p[k]) for k in ['graph','manifest','template']]);src=Path(p['source']);files.extend([src/'train.toml',src/'variables.json']);files.extend(f for k in ['params','states'] for f in (src/k/f'{p["mode"]}.pytree'/f'epoch_{p["epoch"]}').rglob('*') if f.is_file());files.extend(Path(p['directory'])/n for n in ['summary.json','DTR-details.csv','validation-MAE.csv'])
before=protect(files);initial=(B/'handoff-start.sha256').read_text().split()[0];assert before[str(R/'HANDOFF.md')]==initial
save(B/'preservation-check.json',dict(status='before',before=before))
if sys.argv[1]=='prepare':print('protected files',len(before));sys.exit()
rows=[]
for protocol,mat in [('se','CrI3'),('basis','NiBr2')]:
 d=wide.run(protocol,mat,0,B/'pilot'/mat)
 e,*_=wide.resolve(protocol,mat,0)
 a=list(csv.DictReader((Path(e['directory'])/'direction-residuals.csv').open()));b=list(csv.DictReader((d/'direction-residuals.csv').open()))
 assert len(a)==len(b)
 for i,(old,new) in enumerate(zip(a,b)):
  assert all(old[k]==new[k] for k in ['structure_id','atom','azimuth_deg'])
  for k in ['residual','residual_norm','response_norm','zero_noise_norm','SNR']:
   delta=abs(float(old[k])-float(new[k]));rows.append(dict(task=mat,index=i,field=k,old=old[k],new=new[k],absolute_difference=delta,bitwise=float(old[k])==float(new[k])));assert delta<=1e-15,(mat,i,k,delta)
 write(B/f'pilot-compare-{mat}.csv',rows[-len(a)*5:]);print('PILOT_WIDE_PASS',mat,flush=True)
d=check.run(22,B/'pilot/checkpoint-point22');old_dir=Path(p['directory'])
for n,fields in [('DTR-details.csv',['se','residual_norm','response_norm','zero_noise_norm']),('validation-MAE.csv',['MAE','MAE_real_imag'])]:
 a=list(csv.DictReader((old_dir/n).open()));b=list(csv.DictReader((d/n).open()));assert len(a)==len(b)
 for i,(old,new) in enumerate(zip(a,b)):
  for k in fields:
   delta=abs(float(old[k])-float(new[k]));rows.append(dict(task='checkpoint-point22',index=i,field=k,old=old[k],new=new[k],absolute_difference=delta,bitwise=float(old[k])==float(new[k])));assert delta<=1e-15,(n,i,k,delta)
write(B/'pilot-comparison.csv',rows)
a=protect(before);save(B/'preservation-check.json',dict(status='after-pilot',before=before,after=a,all_unchanged=a==before));assert a==before
save(B/'pilot-complete.json',dict(done=True,comparisons=len(rows),max_difference=max(r['absolute_difference'] for r in rows),all_bitwise=all(r['bitwise'] for r in rows)))
print('PILOT_COMPLETE',flush=True)
