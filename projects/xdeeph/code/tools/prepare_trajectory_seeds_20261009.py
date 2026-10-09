"""Prepare, validate and estimate ten training jobs; never submit them."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json, re, tomllib, subprocess, statistics, math
from evaluation import a3_fp64 as a

ROOT=a.ROOT; OUT=ROOT/'control/fp64-x64in-followup-20261009/training-prepared'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True); jobs=[]
    for material,basis in [('CrI3',160),('NiBr2',96)]:
        for stage,seed in [('long',42),('short',43),('long',43),('short',44),('long',44)]:
            run=f'capacity-scan-gaussian-n{basis}'+('-long' if stage=='long' else '')
            m=a.read(ROOT/'results'/material/'se-taylor-v1-fp64'/run/'manifest.json')
            src=Path(m['formal_row']['training_config_path']); base=tomllib.loads(src.read_text())
            log=Path(m['formal_row']['training_log_path']); text=log.read_text()
            epochs=[(int(e),float(t)) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',text)]
            final=max(e for e,t in epochs); interval=max(1,final//10)
            name=f'{material}-G{basis}-{stage}-seed{seed}'; dest=OUT/name; dest.mkdir()
            split=Path(m['checkpoint']['model_path']).parent/'dataset_split.json'
            assert split.exists(); saved_split=dest/'dataset_split.json'; saved_split.write_bytes(split.read_bytes())
            counts={k:len(v) for k,v in a.read(split).items()}
            for k in ('train','validate','test'): assert counts[k]==base['data']['split'][k+'_size']
            config_text=src.read_text().replace(base['data']['outputs_dir'],str(dest/'outputs')).replace('random_seed = 42',f'random_seed = {seed}').replace('latest = false',f'latest = true\nlatest_interval = {interval}\nlatest_num = 10')
            if seed!=42:
                config_text=config_text.replace('[data.split]\n',f'[data.split]\ndataset_split_json = "{saved_split}"\n')
            config=dest/'config.toml';config.write_text(config_text)
            parsed=tomllib.loads(config_text); normalized=json.loads(json.dumps(parsed))
            normalized['data']['outputs_dir']=base['data']['outputs_dir'];normalized['system']['random_seed']=42
            normalized['data']['split'].pop('dataset_split_json',None)
            normalized['process']['train']['checkpoint']=base['process']['train']['checkpoint']
            assert normalized==base
            command=f'{a.RUNTIME_PYTHON} {ROOT}/control/fp64-x64in-followup-20261009/training-prepared/train_guard.py {dest}'
            script=a.job_script(dest,'prepared-'+name,command,dest/'jax-cache')
            script.write_text(script.read_text().replace('#SBATCH --time=04:00:00','#SBATCH --time=7-00:00:00').replace('export JAX_ENABLE_X64=1','export JAX_ENABLE_X64=0'))
            check=subprocess.run([a.DEEPh,'train','--dry-run',str(config)],capture_output=True,text=True)
            (dest/'deeph-preflight.log').write_text(check.stdout+check.stderr); assert check.returncode==0
            test=subprocess.run(['sbatch','--test-only',str(script)],capture_output=True,text=True)
            (dest/'sbatch-test-only.log').write_text(test.stdout+test.stderr); assert test.returncode==0
            model=Path(m['checkpoint']['model_path']); best_bytes=sum(p.stat().st_size for kind in ('params','states') for p in (model/kind/'best.pytree').rglob('*') if p.is_file())
            median=statistics.median(t for e,t in epochs if e>3)
            # Matched patched-runtime trajectory timing, when available.
            plan=a.read(ROOT/'results/summaries/basis-size-comparison/training-trajectories/plan.json')
            entry=next(x for x in plan['entries'] if x['material']==material and x['absolute_basis_num']==basis)
            trajectory_logs=list((Path(entry['run_dir'])/'outputs').glob('*/deepx.log'))
            patched_times=[]
            for pl in trajectory_logs:
                patched_times+= [float(t) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s',pl.read_text()) if int(e)>3]
            runtime_median=statistics.median(patched_times) if patched_times else median
            hours=final*runtime_median/3600
            job={'name':name,'material':material,'stage':stage,'seed':seed,'config':str(config),'script':str(script),'source_config':str(src),'source_config_sha256':a.file_sha256(src),'source_log':str(log),'source_split':str(split),'source_split_sha256':a.file_sha256(split),'split_copy_sha256':a.file_sha256(saved_split),'split_counts':counts,'expected_final_epoch':final,'checkpoint_interval':interval,'expected_periodic_epochs':list(range(interval,final+1,interval))[-10:],'checkpoint_retention':10,'reference_epoch_seconds':runtime_median,'estimated_gpu_hours':hours,'estimated_gpu_hours_with_20pct_and_1h_compile':hours*1.2+1,'params_plus_states_one_checkpoint_bytes':best_bytes,'estimated_11_checkpoints_bytes':best_bytes*11,'status':'prepared_test_only_not_submitted'}
            jobs.append(job);a.save_json(dest/'preparation.json',job)
    a.save_json(OUT/'plan.json',{'status':'prepared_only','jobs':jobs,'total_gpu_hours':sum(j['estimated_gpu_hours'] for j in jobs),'total_gpu_hours_planning':sum(j['estimated_gpu_hours_with_20pct_and_1h_compile'] for j in jobs),'total_checkpoint_bytes':sum(j['estimated_11_checkpoints_bytes'] for j in jobs),'estimate_note':'One GPU per job. Runtime uses median epochs of matched patched-runtime trajectories; checkpoints include params and optimizer states. Extra graph/cache/log disk depends on runtime; reserve another 1 GiB per run.'})
    print(json.dumps(jobs,indent=2))

if __name__=='__main__': prepare()
