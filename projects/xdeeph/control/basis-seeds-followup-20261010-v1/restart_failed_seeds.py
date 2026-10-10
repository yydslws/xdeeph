"""Prepare and submit seven fresh long runs and their replacement evaluation chain."""
import copy
import hashlib
import json
import re
import subprocess
import tomllib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

C = Path(__file__).resolve().parent
OLD = C / 'seed-resumption-20261010'
NEW = C / 'seed-fresh-20261011'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def submit(script, dependency=None):
    args = ['sbatch', '--parsable']
    if dependency:
        args.append('--dependency=' + dependency)
    result = subprocess.run(args + [str(script)], capture_output=True, text=True, check=True)
    job = result.stdout.strip().split(';')[0]
    assert job.isdigit(), result.stdout
    print(script.name, job, flush=True)
    return job

def main():
    NEW.mkdir(exist_ok=True)
    assert not list(NEW.iterdir()), 'Existing attempt must not be overwritten'
    guard = (C / 'resume_seed_guard.py').read_text()
    guard = guard.replace('C=Path(__file__).resolve().parent', f'C=Path("{C}")')
    guard = guard.replace('cli()\n', 'try:\n    cli()\nexcept SystemExit as exc:\n    if exc.code not in (None, 0):\n        raise\n')
    (NEW / 'fresh_guard.py').write_text(guard)
    previous = json.loads((OLD / 'effective-training-submission.json').read_text())
    models = json.loads((OLD / 'effective-models-plan.json').read_text())
    failed = [r for r in previous if r['mode'] == 'continued']
    assert len(failed) == 7
    active = subprocess.run(['squeue', '-u', 'lws', '-h', '-o', '%i'], capture_output=True, text=True, check=True).stdout.split()
    assert all(r['job_id'] not in active for r in failed)
    waiting = []
    for record in previous:
        if record['mode'] != 'continued':
            if record['job_id'] in active:
                waiting.append(record['job_id'])
            else:
                logs = list(Path(record['directory']).glob('outputs/*/deepx.log'))
                assert len(logs) == 1 and 'Use-Best-Epoch' in logs[0].read_text()
                assert f"Epoch {record['expected_final_epoch']} |" in logs[0].read_text()
    records = []
    for old in failed:
        error = Path('/share/lws/slurm') / f"bscompat-{old['name']}-{old['job_id']}.err"
        assert "KeyError: 'vr_focus_size'" in error.read_text()
        meta = json.loads((Path(old['directory']) / 'preparation.json').read_text())
        dest = NEW / old['name']
        dest.mkdir()
        source = Path(meta['source_config'])
        split = Path(meta['source_split'])
        assert sha(source) == meta['source_config_sha256']
        assert sha(split) == meta['source_split_sha256']
        text = source.read_text()
        text = re.sub(r'^random_seed = .*$', f"random_seed = {meta['seed']}", text, flags=re.M)
        text = re.sub(r'^outputs_dir = .*$', f'outputs_dir = "{dest}/outputs"', text, flags=re.M)
        text = text.replace('[data.split]\n', f'[data.split]\ndataset_split_json = "{dest}/dataset_split.json"\n')
        text = text.replace('[process.train.checkpoint]\nbest = true\nlatest = false', '[process.train.checkpoint]\nbest = true\nlatest = true\nlatest_interval = 33\nlatest_num = 10000')
        assert '[process.train.continued]' not in text
        text += '\n[process.train.continued]\nenable = false\n'
        (dest / 'config.toml').write_text(text)
        (dest / 'dataset_split.json').write_bytes(split.read_bytes())
        cfg = tomllib.loads(text)
        base = tomllib.loads(source.read_text())
        normalized = copy.deepcopy(cfg)
        normalized['system']['random_seed'] = base['system']['random_seed']
        normalized['data']['outputs_dir'] = base['data']['outputs_dir']
        normalized['data']['split'].pop('dataset_split_json')
        normalized['process']['train']['checkpoint'] = base['process']['train']['checkpoint']
        normalized['process']['train'].pop('continued')
        assert normalized == base, old['name']
        assert cfg['process']['train']['scheduler']['wcd_decay_steps'] == 202000
        assert sha(dest / 'dataset_split.json') == meta['source_split_sha256']
        meta.update(directory=str(dest), config=str(dest / 'config.toml'), mode='fresh', resume_epoch=0,
                    config_sha256=sha(dest / 'config.toml'), status='prepared', replaced_job=old['job_id'])
        for key in ['resume_kind', 'resume_output', 'job_id', 'submitted_at']:
            meta.pop(key, None)
        meta['protected_hashes'][str(dest / 'dataset_split.json')] = sha(dest / 'dataset_split.json')
        save(dest / 'preparation.json', meta)
        script = (Path(old['directory']) / 'submit.sh').read_text()
        script = script.replace(str(old['directory']), str(dest)).replace('bscompat-', 'bsfresh-')
        script = script.replace(str(C / 'resume_seed_guard.py'), str(NEW / 'fresh_guard.py'))
        # Use the same working fresh-mode guard and runtime as the active B20 long run.
        (dest / 'submit.sh').write_text(script)
        subprocess.run(['bash', '-n', str(dest / 'submit.sh')], check=True)
        records.append(meta)
    scripts = []
    for kind in ['wide', 'report']:
        text = (OLD / f'{kind}-compat-v2.sh').read_text()
        text = text.replace(str(OLD / 'effective-models-plan.json'), str(NEW / 'models-plan.json'))
        text = text.replace('cri-compat-', 'cri-fresh-')
        script = NEW / f'{kind}.sh'
        script.write_text(text)
        subprocess.run(['bash', '-n', str(script)], check=True)
        scripts.append(script)
    finalizer = NEW / 'finalize.py'
    finalizer.write_text('''import hashlib,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
for record in json.loads((P/'effective-training-submission.json').read_text()):
    dest=Path(record['directory'])
    meta=json.loads((dest/'preparation.json').read_text())
    outputs=list((dest/'outputs').glob('*/dataset_split.json'))
    assert len(outputs)==1, record['name']
    output=outputs[0].parent
    assert json.loads(outputs[0].read_text())==json.loads(Path(meta['source_split']).read_text())
    log=(output/'deepx.log').read_text()
    assert f"Epoch {record['expected_final_epoch']} |" in log, record['name']
    assert 'Use-Best-Epoch' in log, record['name']
    epochs=list((output/'model/params/best.pytree').glob('epoch_*'))
    assert epochs and all((e/'_CHECKPOINT_METADATA').exists() for e in epochs)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in meta['protected_hashes'].items())
    receipt=dest/'completion.json'
    if receipt.exists():
        data=json.loads(receipt.read_text());assert data['done'] and data['output']==str(output)
    else:
        receipt.write_text(json.dumps(dict(done=True,output=str(output),source_data_unchanged=True,seed=meta['seed'],resume_epoch=0,verified_by=str(P/'finalize.py')),indent=2)+'\\n')
    print('VERIFIED',record['name'],flush=True)
''')
    finalize_script = NEW / 'finalize.sh'
    finalize_script.write_text(scripts[1].read_text().replace('cri-fresh-basis-report', 'cri-fresh-finalize').replace(str(C / 'report.py') + ' basis', str(finalizer)))
    for script in [Path(r['directory']) / 'submit.sh' for r in records] + scripts + [finalize_script]:
        result = subprocess.run(['sbatch', '--test-only', str(script)], capture_output=True, text=True)
        (script.parent / (script.stem + '-preflight.log')).write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stderr
    save(NEW / 'preflight.json', dict(passed=True, fresh_runs=7, original_configs_and_splits_verified=True,
                                    seed_basis_optimizer_schedule_preserved=True, decay_steps=202000))
    for meta in records:
        meta['job_id'] = submit(Path(meta['directory']) / 'submit.sh')
        meta['submitted_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        save(Path(meta['directory']) / 'submission.json', meta)
        save(NEW / 'training-submission.json', records)
        for model in models:
            if model['id'] == meta['name']:
                model.update(training_directory=meta['directory'], training_job_id=meta['job_id'])
    save(NEW / 'models-plan.json', models)
    replacement = {r['name']: r for r in records}
    effective = [replacement.get(r['name'], r) for r in previous]
    save(NEW / 'effective-training-submission.json', effective)
    dependency = 'afterok:' + ':'.join([r['job_id'] for r in records] + waiting)
    evaluation = dict(finalize=dict(job_id=submit(finalize_script, dependency), dependency=dependency, script=str(finalize_script)))
    save(NEW / 'evaluation-submission.json', evaluation)
    dependency = 'afterok:' + evaluation['finalize']['job_id']
    evaluation['wide'] = dict(job_id=submit(scripts[0], dependency), dependency=dependency, script=str(scripts[0]))
    save(NEW / 'evaluation-submission.json', evaluation)
    dependency = 'afterok:' + evaluation['wide']['job_id']
    evaluation['report'] = dict(job_id=submit(scripts[1], dependency), dependency=dependency, script=str(scripts[1]))
    save(NEW / 'evaluation-submission.json', evaluation)
    (NEW / 'status.md').write_text('用户要求不再续训：7个失败的 CrI3 long 从头训练，seed/split/optimizer/202000 decay steps保持原定义。\n'
                                 '原有运行和已完成的9个fresh任务继续保留，全部16个训练成功后运行新wide和汇总。\n'
                                 '原checkpoint、失败记录、旧依赖链保留；本次未取消或修改活动作业。\n'
                                 + '\n'.join(f"- {r['name']}: {r['job_id']}" for r in records) + '\n'
                                 + f"wide: {evaluation['wide']['job_id']}; report: {evaluation['report']['job_id']}\n")

if __name__ == '__main__':
    main()
