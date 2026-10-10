"""Preserve failed attempts; patch only private checkpoint metadata copies."""
import json,shutil,subprocess,tomllib
from pathlib import Path
from resume_seeds import C,A,sha,save,validate
original=json.loads((A/'submission.json').read_text())
fixed=[]
for entry in original:
 if entry['mode']!='continued':fixed.append(entry);continue
 old=Path(entry['directory']);dest=old.parent/(old.name+'-compat-v2');dest.mkdir(exist_ok=False)
 previous=dest/'retained-source';shutil.copytree(entry['resume_output'],previous)
 train=previous/'model/train.toml';text=train.read_text();assert 'vr_focus_size' not in tomllib.loads(text)['model']['advanced']
 train.write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n'))
 meta=dict(entry,directory=str(dest),resume_output=str(previous),config=str(dest/'config.toml'),script=str(dest/'submit.sh'),failed_attempt=entry['job_id'])
 text=(old/'config.toml').read_text().replace(str(old/'outputs'),str(dest/'outputs')).replace(entry['resume_output'],str(previous))
 (dest/'config.toml').write_text(text);meta['config_sha256']=sha(dest/'config.toml')
 script=(old/'submit.sh').read_text().replace(str(old),str(dest)).replace('bsresume-','bscompat-')
 (dest/'submit.sh').write_text(script)
 meta['protected_hashes']=dict(entry['protected_hashes'])
 for p in previous.rglob('*'):
  if p.is_file():meta['protected_hashes'][str(p)]=sha(p)
 save(dest/'preparation.json',meta);validate(meta)
 meta['job_id']=subprocess.run(['sbatch','--parsable',meta['script']],capture_output=True,text=True,check=True).stdout.strip()
 fixed.append(meta);save(A/'effective-training-submission.json',fixed);print(meta['name'],meta['job_id'],flush=True)
save(A/'effective-training-submission.json',fixed)
models=json.loads((A/'models-plan.json').read_text())
for m in models:
 if m['material']=='CrI3':
  j=next(j for j in fixed if j['name']==m['id']);m['training_directory']=j['directory'];m['training_job_id']=j['job_id']
save(A/'effective-models-plan.json',models)
records={}
for name,dep in [('wide','afterok:'+':'.join(j['job_id'] for j in fixed)),('report',None)]:
 script=A/(name+'-compat-v2.sh');script.write_text((A/(name+'.sh')).read_text().replace(str(A/'models-plan.json'),str(A/'effective-models-plan.json')).replace('cri-resumed-','cri-compat-'))
 if name=='report':dep='afterok:'+records['wide']['job_id']
 check=subprocess.run(['sbatch','--test-only',str(script)],capture_output=True,text=True);assert check.returncode==0,check.stderr
 job=subprocess.run(['sbatch','--parsable','--dependency='+dep,str(script)],capture_output=True,text=True,check=True).stdout.strip()
 records[name]=dict(job_id=job,script=str(script),dependency=dep);save(A/'effective-evaluation-submission.json',records);print(name,job,flush=True)
