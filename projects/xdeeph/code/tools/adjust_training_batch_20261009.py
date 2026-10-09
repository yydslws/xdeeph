"""Prepare the user-approved two-batch plan; submission is a separate step."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, re, statistics, subprocess, tomllib, datetime
from evaluation import a3_fp64 as a

OUT = a.ROOT/'control/fp64-x64in-followup-20261009/training-prepared'

def main():
    plan = a.read(OUT/'plan.json')
    backup = OUT/'plan-before-batch-adjustment.json'
    assert not backup.exists(), 'Adjustment already started; inspect before rerunning'
    backup.write_bytes((OUT/'plan.json').read_bytes())
    cancelled = [j for j in plan['jobs'] if j['seed'] == 42]
    jobs = [j for j in plan['jobs'] if j['seed'] != 42]
    for j in cancelled:
        j['status'] = 'cancelled_before_submission'
        j['reason'] = 'Seeds 43/44 long already provide saved checkpoint trajectories'
        a.save_json(Path(j['config']).parent/'preparation.json', j)
    for seed in (43, 44):
        for stage in ('short', 'long'):
            run = 'retrain-20261002-basis-gaussian-default128'+('-long' if stage == 'long' else '')
            m = a.read(a.ROOT/'results/CrI3/se-taylor-v1-fp64'/run/'manifest.json')
            src = Path(m['formal_row']['training_config_path'])
            base = tomllib.loads(src.read_text())
            log = Path(m['formal_row']['training_log_path'])
            epochs = [(int(e), float(t)) for e,t in re.findall(r'Epoch\s+(\d+)\s*\|\s*Time\s+([\d.]+) s', log.read_text())]
            final = max(e for e,t in epochs)
            interval = 33 if stage == 'long' else 7
            name = f'CrI3-G128-{stage}-seed{seed}'
            dest = OUT/name
            dest.mkdir()
            model = Path(m['checkpoint']['model_path'])
            split = model.parent/'dataset_split.json'
            saved = dest/'dataset_split.json'
            saved.write_bytes(split.read_bytes())
            counts = {k:len(v) for k,v in a.read(split).items()}
            assert all(counts[k] == base['data']['split'][k+'_size'] for k in ('train','validate','test'))
            config_text = src.read_text().replace(base['data']['outputs_dir'], str(dest/'outputs')).replace('random_seed = 42', f'random_seed = {seed}').replace('latest = false', f'latest = true\nlatest_interval = {interval}\nlatest_num = 10')
            config_text = config_text.replace('[data.split]\n', f'[data.split]\ndataset_split_json = "{saved}"\n')
            config = dest/'config.toml'
            config.write_text(config_text)
            normalized = tomllib.loads(config_text)
            assert normalized['system']['device'] == 'gpu*1'
            normalized['data']['outputs_dir'] = base['data']['outputs_dir']
            normalized['system']['random_seed'] = 42
            normalized['data']['split'].pop('dataset_split_json')
            normalized['process']['train']['checkpoint'] = base['process']['train']['checkpoint']
            assert normalized == base
            command = f'{a.RUNTIME_PYTHON} {OUT}/train_guard.py {dest}'
            script = a.job_script(dest, 'prepared-'+name, command, dest/'jax-cache')
            script.write_text(script.read_text().replace('#SBATCH --time=04:00:00', '#SBATCH --time=7-00:00:00').replace('export JAX_ENABLE_X64=1', 'export JAX_ENABLE_X64=0'))
            median = statistics.median(t for e,t in epochs if e > 3)
            size = sum(p.stat().st_size for kind in ('params','states') for p in (model/kind/'best.pytree').rglob('*') if p.is_file())
            j = dict(name=name, material='CrI3', stage=stage, seed=seed, config=str(config), script=str(script), source_config=str(src), source_config_sha256=a.file_sha256(src), source_log=str(log), source_split=str(split), source_split_sha256=a.file_sha256(split), split_copy_sha256=a.file_sha256(saved), split_counts=counts, expected_final_epoch=final, checkpoint_interval=interval, expected_periodic_epochs=list(range(interval,final+1,interval))[-10:], checkpoint_retention=10, reference_epoch_seconds=median, estimated_gpu_hours=final*median/3600, estimated_gpu_hours_with_20pct_and_1h_compile=final*median/3600*1.2+1, params_plus_states_one_checkpoint_bytes=size, estimated_11_checkpoints_bytes=size*11, status='prepared_not_submitted')
            jobs.append(j)
    for j in jobs:
        j['batch'] = 1 if j['material']=='CrI3' and j['seed']==43 else 2
        dest = Path(j['config']).parent
        script = Path(j['script'])
        if j['batch'] == 1:
            content = script.read_text()
            command = f'{a.RUNTIME_PYTHON} {OUT}/train_guard.py {dest}'
            telemetry = f'{a.RUNTIME_PYTHON} {OUT}/gpu_telemetry.py {dest}/gpu-telemetry.jsonl &\ntelemetry_pid=$!\ntrap \'kill "$telemetry_pid" 2>/dev/null || true\' EXIT\n'
            assert content.count(command) == 1
            script.write_text(content.replace(command, telemetry+command))
        assert '--dependency' not in script.read_text()
        for label, args in [('deeph-preflight-batch-adjusted.log',[a.DEEPh,'train','--dry-run',j['config']]), ('sbatch-test-only-batch-adjusted.log',['sbatch','--test-only',j['script']])]:
            check = subprocess.run(args, capture_output=True, text=True)
            (dest/label).write_text(check.stdout+check.stderr)
            assert check.returncode == 0, (j['name'], label, check.stderr)
        j['status'] = 'prepared_test_only_not_submitted'
        a.save_json(dest/'preparation.json', j)
        print(j['name'], 'checks passed', flush=True)
    plan.update(status='checked_ready_for_first_batch', jobs=jobs, cancelled_jobs=cancelled, adjusted_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    for key, field in [('total_gpu_hours','estimated_gpu_hours'), ('total_gpu_hours_planning','estimated_gpu_hours_with_20pct_and_1h_compile'), ('total_checkpoint_bytes','estimated_11_checkpoints_bytes')]:
        plan[key] = sum(j[field] for j in jobs)
    a.save_json(OUT/'plan.json', plan)

if __name__ == '__main__':
    main()
