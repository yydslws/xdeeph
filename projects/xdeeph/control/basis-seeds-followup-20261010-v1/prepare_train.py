import json,re,tomllib,hashlib,statistics,subprocess
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); C=R/'control/basis-seeds-followup-20261010-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
jobs=[]
reference=R/'control/energy-validation-20261009-v1/second-batch-cachefixed/CrI3-G128-long-seed44/submit.sh'
guard=R/'control/energy-validation-20261009-v1/second-batch-cachefixed/train_guard.py'
(C/'train_guard.py').write_text(guard.read_text())
for stage in ['long','short']:
 for basis in ['G96','B12','B16','B20']:
  for seed in [43,44]:
   run=f'capacity-scan-{"gaussian" if basis[0]=="G" else "bessel"}-n{basis[1:]}' + ('-long' if stage=='long' else '')
   m=json.loads((R/f'results/CrI3/se-taylor-v1-fp64/{run}/manifest.json').read_text())
   src=Path(m['formal_row']['training_config_path']);base=tomllib.loads(src.read_text());split=Path(m['checkpoint']['model_path']).parent/'dataset_split.json'
   name=f'CrI3-{basis}-{stage}-seed{seed}';dest=C/'training'/name;dest.mkdir(parents=True,exist_ok=False)
   (dest/'dataset_split.json').write_bytes(split.read_bytes())
   text=src.read_text().replace(base['data']['outputs_dir'],str(dest/'outputs')).replace('random_seed = 42',f'random_seed = {seed}')
   text=text.replace('[data.split]\n',f'[data.split]\ndataset_split_json = "{dest}/dataset_split.json"\n')
   # Retain all periodic checkpoints rather than pruning persistent training data.
   text=text.replace('latest = false',f'latest = true\nlatest_interval = {33 if stage=="long" else 7}\nlatest_num = 10000')
   config=dest/'config.toml';config.write_text(text);cfg=tomllib.loads(text)
   assert cfg['system']['device']=='gpu*1' and cfg['data']['dataloader']['batch_size']==1
   assert cfg['process']['train']['scheduler']==base['process']['train']['scheduler']
   log=Path(m['formal_row']['training_log_path']);epochs=[(int(e),float(t)) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',log.read_text())]
   meta=dict(name=name,basis=basis,stage=stage,seed=seed,source_config=str(src),source_config_sha256=sha(src),source_split=str(split),source_split_sha256=sha(split),config=str(config),estimated_gpu_hours=statistics.median(t for e,t in epochs if e>3)*max(e for e,t in epochs)/3600,expected_final_epoch=max(e for e,t in epochs),status='prepared')
   save(dest/'preparation.json',meta)
   script=reference.read_text().replace('shared-cache-CrI3-G128-long-seed44','bsfollow-'+name).replace('qdd10nb24a03g1','qdd10nb24a10g1').replace(str(reference.parent),str(dest)).replace(str(guard),str(C/'train_guard.py')).replace(str(R/'control/energy-validation-20261009-v1/second-batch/shared-jax-cache/CrI3-G128'),str(C/'shared-training-cache'/basis))
   (dest/'submit.sh').write_text(script)
   check=subprocess.run(['/share/lws/environments/deeph/bin/deeph','train','--dry-run',str(config)],capture_output=True,text=True);(dest/'preflight.log').write_text(check.stdout+check.stderr);assert check.returncode==0,check.stderr
   check=subprocess.run(['sbatch','--test-only',str(dest/'submit.sh')],capture_output=True,text=True);(dest/'sbatch-test.log').write_text(check.stdout+check.stderr);assert check.returncode==0,check.stderr
   meta['script']=str(dest/'submit.sh');jobs.append(meta)
save(C/'training-plan.json',jobs)
print(json.dumps([dict(name=j['name'],hours=round(j['estimated_gpu_hours'],2)) for j in jobs],indent=2))
