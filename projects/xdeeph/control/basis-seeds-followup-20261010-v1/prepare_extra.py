import json,tomllib,re,statistics,math
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');C=R/'control/basis-seeds-followup-20261010-v1';jobs=[]
for material,variant in [('CrI3','double-long'),('NiBr2','double-long'),('CrI3','dropout005'),('CrI3','weightdecay3x')]:
 manifest=json.loads((R/f'results/{material}/se-taylor-v1-fp64/capacity-scan-gaussian-n96-long/manifest.json').read_text());src=Path(manifest['formal_row']['training_config_path']);base=tomllib.loads(src.read_text());split=Path(manifest['checkpoint']['model_path']).parent/'dataset_split.json';text=src.read_text()
 name=f'{material}-G96-{variant}-seed42';dest=C/'extra-training'/name;dest.mkdir(parents=True,exist_ok=False);(dest/'dataset_split.json').write_bytes(split.read_bytes())
 text=text.replace(base['data']['outputs_dir'],str(dest/'outputs')).replace('[data.split]\n',f'[data.split]\ndataset_split_json = "{dest}/dataset_split.json"\n')
 log=Path(manifest['formal_row']['training_log_path']);times=[(int(e),float(t)) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',log.read_text())];final=max(e for e,t in times)
 # Use recently completed matched G96 seed trajectories when available.
 recent=C.parent/'energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-long-seed43' if material=='NiBr2' else R/'runs/CrI3/runs-v3/capacity-scan-gaussian-n96-long-trajectory-20261007'
 t=[float(t) for p in recent.glob('outputs/*/deepx.log') for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',p.read_text()) if int(e)>3]
 median=statistics.median(t) if t else statistics.median(t for e,t in times if e>3)
 if variant=='double-long':
  text=text.replace('wcd_decay_steps = 202000','wcd_decay_steps = 404000');final=math.ceil((404000-4000)/base['data']['split']['train_size'])+1;interval=max(1,round(final/15))
 elif variant=='dropout005':text=text.replace('dropout_rate = 0.0','dropout_rate = 0.05');interval=33
 else:
  text=text.replace('muon_weight = 0.001','muon_weight = 0.003').replace('muon_adamw_weight = 0.001','muon_adamw_weight = 0.003');interval=33
 text=text.replace('latest = false',f'latest = true\nlatest_interval = {interval}\nlatest_num = 10000');(dest/'config.toml').write_text(text)
 cfg=tomllib.loads(text);assert cfg['data']['dataloader']['batch_size']==1 and cfg['system']['device']=='gpu*1'
 hours=median*final/3600
 jobs.append(dict(name=name,config=str(dest/'config.toml'),source_config=str(src),source_split=str(split),estimated_final_epoch=final,checkpoint_interval=interval,periodic_checkpoint_count=final//interval,reference_epoch_seconds=median,estimated_gpu_hours=hours,planning_gpu_hours=hours*1.2+1,status='prepared_not_submitted_no_spare_gpu'))
(C/'extra-training-plan.json').write_text(json.dumps(jobs,indent=2)+'\n');print(json.dumps(jobs,indent=2))
