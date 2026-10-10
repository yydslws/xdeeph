"""Private legacy Gaussian config adapter; never changes retained checkpoints."""
from pathlib import Path
import json,tomllib,shutil,subprocess,os,hashlib
OUT=Path(__file__).resolve().parent
m=json.loads((OUT/'manifest.json').read_text());assert not (OUT/'historical-adapters.json').exists()
failures=json.loads((OUT/'attempt-failures.json').read_text());adapters=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
for model in m['models']:
 if not model['identity'].startswith('historical-'):continue
 source=Path(model['model_path']);dest=OUT/'runtime-models-legacy'/model['material']/model['name']/'model'
 shutil.copytree(source,dest)
 cfg=dest/'train.toml';original=tomllib.loads(cfg.read_text());adv=original['model']['advanced'];assert all(k not in adv for k in ['basis_rmax','basis_type','basis_num']);assert 'gaussian_basis_rmax' in adv
 # Map the historical Gaussian radius, rather than guessing the newer 7.5 default.
 additions={'basis_rmax':adv['gaussian_basis_rmax'],'basis_type':'gaussian','basis_num':0}
 if model['material']=='NiBr2' and 'vr_focus_size' not in adv:additions['vr_focus_size']=256
 lines=''.join(f'{k} = '+(json.dumps(v) if isinstance(v,str) else str(v))+'\n' for k,v in additions.items())
 cfg.write_text(cfg.read_text().replace('[model.advanced]\n','[model.advanced]\n'+lines,1));expected=json.loads(json.dumps(original));expected['model']['advanced'].update(additions);assert tomllib.loads(cfg.read_text())==expected
 for p in source.rglob('*'):
  if p.is_file() and p.name!='train.toml':assert sha(p)==sha(dest/p.relative_to(source))
 adapters.append({'model':model['key'],'source':str(source),'private_copy':str(dest),'added_legacy_fields':additions,'basis_radius_evidence':'original model.advanced.gaussian_basis_rmax; Gaussian default 0 expands to 128 per common/basis_semantics.py','checkpoint_payloads_identical':True})
 for job in m['jobs']:
  if job['model_key']!=model['key']:continue
  old=Path(job['directory']);rt=json.loads((old/'runtime.json').read_text());assert not rt['success'];assert "no attribute 'basis_rmax'" in (old/'inference.log').read_text()
  failures.append({'job_id':rt['job_id'],'reason':'历史 train.toml 缺新版 basis_rmax/basis_type/basis_num；建模前失败，无预测。私有副本按原 gaussian_basis_rmax 迁移，源文件不改。'})
  new=old.with_name(old.name+'--legacy-compatible');new.mkdir()
  text=(old/'config.toml').read_text();old_model=tomllib.loads(text)['model']['model_dir'];text=text.replace(old_model,str(dest)).replace(str(old),str(new));(new/'config.toml').write_text(text);(new/'submit.sh').write_text((old/'submit.sh').read_text().replace(str(old),str(new)))
  job.update(directory=str(new));(new/'job.json').write_text(json.dumps(job,indent=2)+'\n')
(OUT/'historical-adapters.json').write_text(json.dumps(adapters,indent=2)+'\n');(OUT/'attempt-failures.json').write_text(json.dumps(failures,indent=2,ensure_ascii=False)+'\n');(OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
# First prove that legacy models restore and execute before submitting the full retry set.
sub=[];env={k:v for k,v in os.environ.items() if not k.startswith('SBATCH_')}
for job in m['jobs']:
 if not (('--historical-batch-2-2026' in job['name']) and job['bs']==2):continue
 d=Path(job['directory']);r=subprocess.run(['sbatch','--parsable','--nodelist=qdd10nb24a04g1',f'--output={d}/slurm-%j.out',f'--error={d}/slurm-%j.err',str(d/'submit.sh')],env=env,capture_output=True,text=True,check=True);sub.append({'name':job['name'],'job_id':r.stdout.strip(),'directory':str(d)});print(sub[-1],flush=True)
(OUT/'submission-historical-pilots.json').write_text(json.dumps(sub,indent=2)+'\n')
